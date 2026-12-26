"""Encrypted journal of the events an authenticated chat client was sent."""
import json
import logging
from uuid import UUID, uuid4

import anyio
from starlette.responses import StreamingResponse

from infra.graph_checkpointer import checkpoint_thread_id, get_graph_checkpointer_manager

logger = logging.getLogger(__name__)


class ChatStreamingResponse(StreamingResponse):
    async def stream_response(self, send):
        try:
            await super().stream_response(send)
        finally:
            with anyio.move_on_after(4, shield=True):
                await self.body_iterator.aclose()


SCHEMA = """
CREATE TABLE IF NOT EXISTS nexusmind_session_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    owner_thread TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    content_type TEXT NOT NULL,
    content BYTEA NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_nexusmind_session_events_cursor
    ON nexusmind_session_events(owner_thread, event_id);
CREATE INDEX IF NOT EXISTS idx_nexusmind_session_events_turn
    ON nexusmind_session_events(owner_thread, turn_id, event_id);
ALTER TABLE nexusmind_session_events ADD COLUMN IF NOT EXISTS event_key TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS idx_nexusmind_session_events_dedup
    ON nexusmind_session_events(owner_thread, turn_id, event_key);
CREATE TABLE IF NOT EXISTS nexusmind_turn_requests (
    owner_principal TEXT NOT NULL,
    request_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    session_id TEXT,
    owner_thread TEXT,
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY(owner_principal, request_id)
);
CREATE INDEX IF NOT EXISTS idx_nexusmind_turn_requests_owner_thread
    ON nexusmind_turn_requests(owner_thread, turn_id);
"""


class BranchBoundaryError(ValueError):
    pass


BRANCH_EVENTS = {"user", "intent", "node_start", "node_complete", "tool_start",
                 "tool_result", "answer", "finished", "recovered"}
OPEN_TURN_EVENTS = BRANCH_EVENTS - {"finished", "recovered"}


def branch_history(entries, boundary):
    """Build a child transcript and a separate, display-only open-turn preview."""
    inherited = []
    turns = {}
    completed = {}
    for entry in entries:
        position, turn, event = entry["id"], entry["turn_id"], entry["event"]
        kind = event.get("type")
        if kind == "forked":
            inherited = event["messages"]
        elif kind == "user":
            turns[turn] = {"position": position, "query": event["content"], "answer": [],
                           "failed": False, "activity": []}
        elif turn in turns:
            current = turns[turn]
            if kind in {"node_start", "node_complete", "tool_start", "tool_result"}:
                current["activity"].append(event)
            elif kind == "answer":
                current["answer"].append(event["content"])
            elif kind in {"error", "interrupted"}:
                current["failed"] = True
            elif kind in {"finished", "recovered"}:
                answer = (event["content"] if kind == "recovered" else
                          "" if current["failed"] else "".join(current["answer"]))
                if answer.strip():
                    completed[turn] = (current["position"], current["query"], answer)
        if position != boundary:
            continue
        if kind not in BRANCH_EVENTS or turn not in turns:
            raise BranchBoundaryError("branch_event_unsupported")
        history = list(inherited)
        for _, query, answer in sorted(completed.values()):
            history.extend([{"role": "user", "content": query},
                            {"role": "assistant", "content": answer}])
        preview = None
        if kind in OPEN_TURN_EVENTS and turn not in completed and not turns[turn]["failed"]:
            current = turns[turn]
            history.append({"role": "user", "content": current["query"]})
            preview = fork_preview(current)
        elif kind in OPEN_TURN_EVENTS or turn not in completed:
            raise BranchBoundaryError("branch_requires_valid_turn")
        if sum(len(item["content"]) for item in history) > 1_000_000:
            raise BranchBoundaryError("branch_history_too_large")
        return history, preview
    raise KeyError("branch_event_not_found")


def fork_preview(turn):
    open_tools = {}
    open_nodes = {}
    activity = []
    for event in turn["activity"]:
        kind = event["type"]
        if kind in {"tool_start", "tool_result"} and event.get("call_id"):
            key = event["call_id"]
            item = {field: event[field] for field in ("call_id", "tool_name", "status") if field in event}
            activity.append({"type": kind, **item})
            if kind == "tool_start":
                open_tools[key] = item
            else:
                open_tools.pop(key, None)
        elif kind in {"node_start", "node_complete"} and event.get("node"):
            node = event["node"]
            if kind == "node_start":
                open_nodes[node] = open_nodes.get(node, 0) + 1
            elif open_nodes.get(node, 0) > 0:
                open_nodes[node] -= 1
    for tool in open_tools.values():
        activity.append({**tool, "type": "tool_closed_at_fork", "status": "unfinished_at_fork"})
    for node, count in open_nodes.items():
        if count > 0:
            activity.append({"type": "node_closed_at_fork", "node": node, "count": count})
    return {"partial_answer": "".join(turn["answer"])[:16000], "activity": activity,
            "status": "closed_at_fork"}


class SessionEventJournal:
    def __init__(self, user_id: int, tenant_id: str):
        self.user_id = user_id
        self.tenant_id = tenant_id or "default"
        self.manager = get_graph_checkpointer_manager()

    async def append(self, session_id: str, turn_id: str, event: dict) -> int | None:
        saver = self.manager.require_saver()
        content_type, content = saver.serde.dumps_typed(event)
        owner_thread = checkpoint_thread_id(session_id, self.user_id, self.tenant_id)
        # Identity sequences are allocated before commit. A thread-local
        # advisory transaction lock prevents a later cursor becoming visible
        # while an earlier event for that *same* thread is still uncommitted.
        # Gaps between different owner threads are normal.
        kind = event.get("type")
        key = kind if kind in {"user", "finished", "recovered", "interrupted"} else None
        async with self.manager.pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                               (owner_thread + ":events",))
            result = await conn.execute("""
                INSERT INTO nexusmind_session_events(owner_thread, turn_id, content_type, content, event_key)
                SELECT %s, %s, %s, %s, %s FROM nexusmind_session_registry
                WHERE session_id=%s AND user_id=%s AND tenant_id=%s AND status='active'
                FOR SHARE
                ON CONFLICT (owner_thread,turn_id,event_key) DO NOTHING
                RETURNING event_id
            """, (owner_thread, turn_id, content_type, content, key,
                  session_id, self.user_id, self.tenant_id))
            row = await result.fetchone()
            if row is not None and kind in {"finished", "recovered", "interrupted", "recovery_interrupted"}:
                status = "interrupted" if kind in {"interrupted","recovery_interrupted"} else event.get("status","completed")
                if status not in {"completed","failed","interrupted","refused","timeout"}:
                    status = "failed"
                await conn.execute("""
                    UPDATE nexusmind_turn_requests SET status=%s,updated_at=NOW()
                    WHERE owner_thread=%s AND turn_id=%s
                     AND (status='running' OR (%s='recovered' AND status IN ('failed','interrupted','timeout')))
                """,(status,owner_thread,turn_id,kind))
            if row is None and key is not None:
                duplicate = await (await conn.execute("""
                    SELECT e.event_id,e.content_type,e.content FROM nexusmind_session_events e
                    JOIN nexusmind_session_registry owner ON owner.session_id=%s
                        AND owner.user_id=%s AND owner.tenant_id=%s AND owner.status='active'
                    WHERE e.owner_thread=%s AND e.turn_id=%s AND e.event_key=%s
                """, (session_id, self.user_id, self.tenant_id, owner_thread, turn_id, key))).fetchone()
                if duplicate:
                    existing = saver.serde.loads_typed((duplicate["content_type"], bytes(duplicate["content"])))
                    if existing != event:
                        raise RuntimeError("conflicting_turn_event")
                    return duplicate["event_id"]
        return row["event_id"] if row else None

    async def page(self, session_id: str, after: int, limit: int, *,
                   through=9223372036854775807, include_seed=False) -> dict | None:
        saver = self.manager.require_saver()
        owner_thread = checkpoint_thread_id(session_id, self.user_id, self.tenant_id)
        async with self.manager.pool.connection() as conn, conn.transaction():
            owner = await (await conn.execute("""
                SELECT 1 FROM nexusmind_session_registry
                WHERE session_id=%s AND user_id=%s AND tenant_id=%s AND status='active' FOR SHARE
            """, (session_id, self.user_id, self.tenant_id))).fetchone()
            if owner is None:
                return None
            rows = await (await conn.execute("""
                SELECT event_id, turn_id, content_type, content, created_at
                FROM nexusmind_session_events WHERE owner_thread=%s AND event_id>%s AND event_id<=%s
                ORDER BY event_id LIMIT %s
            """, (owner_thread, after, through, limit + 1))).fetchall()
        events = [{"id": row["event_id"], "turn_id": row["turn_id"],
                   "created_at": row["created_at"].isoformat(),
                   "event": saver.serde.loads_typed((row["content_type"], bytes(row["content"])))}
                  for row in rows[:limit]]
        if not include_seed:
            for entry in events:
                if entry["event"].get("type") == "forked":
                    entry["event"].pop("messages", None)
        return {"version": 1, "events": events, "has_more": len(rows) > limit,
                "after": events[-1]["id"] if events else after}

    async def history_at(self, session_id, event_id):
        await self._check_boundary(session_id, event_id)
        entries = []
        after = 0
        count = 0
        relevant = BRANCH_EVENTS | {"forked", "error", "interrupted"}
        while after < event_id:
            page = await self.page(session_id, after, 250, through=event_id, include_seed=True)
            if page is None or not page["events"]:
                raise KeyError("branch_event_not_found")
            count += len(page["events"])
            entries.extend(entry for entry in page["events"] if entry["event"].get("type") in relevant)
            if count > 50_000:
                raise BranchBoundaryError("branch_event_limit")
            after = page["after"]
        return branch_history(entries, event_id)

    async def _check_boundary(self, session_id, event_id):
        owner_thread = checkpoint_thread_id(session_id, self.user_id, self.tenant_id)
        async with self.manager.pool.connection() as conn:
            row = await (await conn.execute("""
                SELECT e.content_type,e.content FROM nexusmind_session_events e
                JOIN nexusmind_session_registry r ON r.session_id=%s
                    AND r.user_id=%s AND r.tenant_id=%s AND r.status='active'
                WHERE e.owner_thread=%s AND e.event_id=%s
            """, (session_id,self.user_id,self.tenant_id,owner_thread,event_id))).fetchone()
        if row is None:
            raise KeyError("branch_event_not_found")
        event = self.manager.require_saver().serde.loads_typed((row["content_type"], bytes(row["content"])))
        if event.get("type") not in BRANCH_EVENTS:
            raise BranchBoundaryError("branch_event_unsupported")

    async def save_branch_seed(self, conn, session_id, parent_id, event_id, messages, preview):
        owner_thread = checkpoint_thread_id(session_id, self.user_id, self.tenant_id)
        content_type, content = self.manager.require_saver().serde.dumps_typed({
            "type": "forked", "source_session_id": parent_id, "source_event_id": event_id,
            "messages": messages, "branch_preview": preview,
        })
        parent_thread = checkpoint_thread_id(parent_id, self.user_id, self.tenant_id)
        await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                           (owner_thread + ":events",))
        result = await conn.execute("""
            INSERT INTO nexusmind_session_events(owner_thread,turn_id,content_type,content)
            SELECT %s,%s,%s,%s FROM nexusmind_session_registry r
                JOIN nexusmind_session_events e ON e.owner_thread=%s AND e.event_id=%s
            WHERE r.session_id=%s AND r.user_id=%s AND r.tenant_id=%s AND r.status='active'
            FOR SHARE OF r
        """, (owner_thread, uuid4().hex, content_type, content, parent_thread, event_id,
              parent_id, self.user_id, self.tenant_id))
        if result.rowcount != 1:
            raise KeyError("branch_event_not_found")

    async def partial_answer(self, session_id: str, run_id: str) -> str:
        return (await self.turn_snapshot(session_id, run_id))[0]

    async def turn_snapshot(self, session_id: str, run_id: str) -> tuple[str, int | None]:
        """Pair partial text and the latest open stream boundary in one authorized read."""
        saver = self.manager.require_saver()
        owner_thread = checkpoint_thread_id(session_id, self.user_id, self.tenant_id)
        async with self.manager.pool.connection() as conn:
            rows = await (await conn.execute("""
                SELECT event.event_id, event.content_type, event.content FROM nexusmind_session_events event
                JOIN nexusmind_session_registry owner ON owner.session_id=%s
                    AND owner.user_id=%s AND owner.tenant_id=%s AND owner.status='active'
                WHERE event.owner_thread=%s AND event.turn_id=%s ORDER BY event.event_id
            """, (session_id, self.user_id, self.tenant_id, owner_thread, run_id))).fetchall()
        return self._stream_snapshot(session_id, run_id, (
            (row["event_id"], saver.serde.loads_typed((row["content_type"], bytes(row["content"]))))
            for row in rows
        ))

    @staticmethod
    def _stream_snapshot(session_id, run_id, entries):
        chunks = []
        start = None
        for seq, event in entries:
            kind = event.get("type")
            if kind == "session":
                chunks.clear()
                start = seq if (event.get("session_id") == session_id and event.get("durable")
                                and event.get("run_id") == run_id) else None
            elif kind in {"interrupted", "finished", "recovered", "error"}:
                start = None
            elif kind == "answer":
                chunks.append(event.get("content", ""))
        return "".join(chunks), start

    async def record_stream(self, frames, query: str, *, typed=False, receipt=None):
        """Use the server-issued session ID and commit frames before yielding."""
        session_id = None
        turn_id = uuid4().hex
        finished = False
        previous = None
        try:
            async for frame in frames:
                event = json.loads(frame.removeprefix("data: "))
                if event.get("type") == "session" and not session_id:
                    sid = event.get("session_id")
                    turn_id = event.get("run_id") or turn_id
                    if sid and await self.append(sid, turn_id, {"type": "user", "content": query}) is not None:
                        session_id = sid
                        if receipt:
                            await receipt.bind(sid, turn_id)
                if session_id:
                    sequence = await self.append(session_id, turn_id, event)
                    if sequence is not None:
                        # IDs are global. A gap is meaningful only relative to this stream.
                        link = f": prev {previous}\n" if previous is not None else ""
                        if typed:
                            from infra.agent_runtime import project
                            item = project(session_id, [dict(id=sequence, turn_id=turn_id, event=event)])[0]
                            # Legacy event fields remain at top level; opt-in clients
                            # additionally see the stable item/cursor envelope.
                            frame = f"data: {json.dumps({**event, 'item': item}, ensure_ascii=False)}\n\n"
                        frame = f"id: {sequence}\n{link}{frame}"
                        previous = sequence
                if event.get("type") == "finished":
                    finished = True
                    if receipt:
                        await receipt.finish(event.get("status", "completed"))
                yield frame
        finally:
            with anyio.move_on_after(3, shield=True):
                await frames.aclose()
                if session_id and not finished:
                    try:
                        await self.append(session_id, turn_id, {"type": "interrupted"})
                    except Exception:
                        logger.exception("会话中断事件保存失败")
                if receipt and not finished:
                    try:
                        await receipt.finish("interrupted")
                    except Exception:
                        logger.exception("执行回执保存失败")

class TurnRequestConflict(RuntimeError):
    def __init__(self, code, receipt=None):
        super().__init__(code)
        self.code = code
        self.receipt = receipt or {}


class TurnReceipt:
    """Durable idempotency receipt, scoped to the authenticated principal.

    A duplicate never dispatches the model or tools again. The caller gets
    the existing receipt and can read/recover its canonical session.
    """
    def __init__(self, user_id, tenant_id, request_id, manager, principal, run_id):
        self.user_id = user_id
        self.tenant_id = tenant_id
        self.request_id = request_id
        self.manager = manager
        self.principal = principal
        self.run_id = run_id
        self.session_id = None

    @classmethod
    async def begin(cls, user_id, tenant_id, request_id, body, context):
        if user_id <= 0:
            raise PermissionError("authenticated_turn_required")
        rid = UUID(str(request_id)).hex
        manager = get_graph_checkpointer_manager()
        manager.require_saver()
        principal = checkpoint_thread_id("__turn_requests__", user_id, tenant_id)
        # Store only a keyed fingerprint, not the submitted text or parameters.
        material = dict(body)
        material.pop("request_id", None)
        material.pop("protocol", None)
        # Include the actual resolved policy as well as its version marker in
        # the keyed fingerprint; the receipt never stores policy contents.
        material["resolved_policy"] = [context.domain, context.project, context.policy_hash,
                                      context.team, context.role, context.policy]
        canonical = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        fingerprint = checkpoint_thread_id("turn-request:" + canonical, user_id, tenant_id)
        run_id = uuid4().hex
        async with manager.pool.connection() as conn, conn.transaction():
            added = await (await conn.execute("""
                INSERT INTO nexusmind_turn_requests(owner_principal,request_id,fingerprint,turn_id,status)
                VALUES (%s,%s,%s,%s,'running') ON CONFLICT DO NOTHING RETURNING turn_id
            """, (principal,rid,fingerprint,run_id))).fetchone()
            if added is None:
                row = await (await conn.execute("""
                    SELECT fingerprint,session_id,turn_id,status FROM nexusmind_turn_requests
                    WHERE owner_principal=%s AND request_id=%s
                """, (principal,rid))).fetchone()
                if not row or row["fingerprint"] != fingerprint:
                    raise TurnRequestConflict("request_id_conflict")
                # Don't disclose a deleted session as if still recoverable.
                receipt = {"turn_id": row["turn_id"], "status": row["status"]}
                if row["status"] != "deleted" and row["session_id"]:
                    receipt["session_id"] = row["session_id"]
                raise TurnRequestConflict("duplicate_turn", receipt)
        return cls(user_id, tenant_id, rid, manager, principal, run_id)

    async def bind(self, session_id, run_id):
        if self.run_id != run_id:
            raise RuntimeError("turn_request_run_mismatch")
        thread = checkpoint_thread_id(session_id, self.user_id, self.tenant_id)
        async with self.manager.pool.connection() as conn:
            row = await (await conn.execute("""
                UPDATE nexusmind_turn_requests SET session_id=%s,owner_thread=%s,updated_at=NOW()
                WHERE owner_principal=%s AND request_id=%s AND turn_id=%s AND status='running'
                    AND (session_id IS NULL OR session_id=%s) RETURNING session_id
            """,(session_id,thread,self.principal,self.request_id,self.run_id,session_id))).fetchone()
        if not row:
            raise RuntimeError("turn_request_bind_failed")
        self.session_id = session_id

    async def finish(self, status):
        status = status if status in {"completed", "failed", "interrupted", "refused", "timeout"} else "failed"
        async with self.manager.pool.connection() as conn:
            await conn.execute("""
                UPDATE nexusmind_turn_requests SET status=%s,updated_at=NOW()
                WHERE owner_principal=%s AND request_id=%s AND turn_id=%s AND status='running'
            """,(status,self.principal,self.request_id,self.run_id))

    @staticmethod
    async def recovered(user_id, tenant_id, session_id, run_id):
        manager = get_graph_checkpointer_manager()
        thread = checkpoint_thread_id(session_id,user_id,tenant_id)
        async with manager.pool.connection() as conn:
            await conn.execute("""
                UPDATE nexusmind_turn_requests SET status='completed',updated_at=NOW()
                WHERE owner_thread=%s AND turn_id=%s AND status IN ('running','interrupted','failed','timeout')
            """,(thread,run_id))
