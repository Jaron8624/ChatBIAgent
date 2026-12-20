"""Encrypted journal of the events an authenticated chat client was sent."""
import json
import logging
from uuid import uuid4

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
        async with self.manager.pool.connection() as conn:
            result = await conn.execute("""
                INSERT INTO nexusmind_session_events(owner_thread, turn_id, content_type, content)
                SELECT %s, %s, %s, %s FROM nexusmind_session_registry
                WHERE session_id=%s AND user_id=%s AND tenant_id=%s AND status='active'
                FOR SHARE
                RETURNING event_id
            """, (owner_thread, turn_id, content_type, content,
                  session_id, self.user_id, self.tenant_id))
            row = await result.fetchone()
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

    async def record_stream(self, frames, query: str):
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
                if session_id:
                    sequence = await self.append(session_id, turn_id, event)
                    if sequence is not None:
                        # IDs are global. A gap is meaningful only relative to this stream.
                        link = f": prev {previous}\n" if previous is not None else ""
                        frame = f"id: {sequence}\n{link}{frame}"
                        previous = sequence
                finished = event.get("type") == "finished"
                yield frame
        finally:
            with anyio.move_on_after(3, shield=True):
                await frames.aclose()
                if session_id and not finished:
                    try:
                        await self.append(session_id, turn_id, {"type": "interrupted"})
                    except Exception:
                        logger.exception("会话中断事件保存失败")
