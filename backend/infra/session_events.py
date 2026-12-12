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


def branch_history(entries, boundary):
    """Project only settled user-visible turns through an exact journal cursor."""
    inherited = []
    turns = {}
    completed = {}
    for entry in entries:
        position, turn, event = entry["id"], entry["turn_id"], entry["event"]
        kind = event.get("type")
        if kind == "forked":
            inherited = event["messages"]
        elif kind == "user":
            turns[turn] = {"position": position, "query": event["content"], "answer": [], "failed": False}
        elif turn in turns:
            current = turns[turn]
            if kind == "answer":
                current["answer"].append(event["content"])
            elif kind in {"error", "interrupted"}:
                current["failed"] = True
            elif kind in {"finished", "recovered"}:
                answer = (event["content"] if kind == "recovered" else
                          "" if current["failed"] else "".join(current["answer"]))
                if answer.strip():
                    completed[turn] = (current["position"], current["query"], answer)
                elif position == boundary:
                    raise BranchBoundaryError("branch_requires_completed_answer")
        if position == boundary:
            if kind not in {"finished", "recovered"} or turn not in completed:
                raise BranchBoundaryError("branch_requires_completed_answer")
            history = list(inherited)
            for _, query, answer in sorted(completed.values()):
                history.extend([{"role": "user", "content": query},
                                {"role": "assistant", "content": answer}])
            if sum(len(item["content"]) for item in history) > 1_000_000:
                raise BranchBoundaryError("branch_history_too_large")
            return history
    raise KeyError("branch_event_not_found")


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
        relevant = {"forked", "user", "answer", "error", "interrupted", "finished", "recovered"}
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
        if event.get("type") not in {"finished", "recovered"}:
            raise BranchBoundaryError("branch_requires_completed_answer")

    async def save_branch_seed(self, conn, session_id, parent_id, event_id, messages):
        owner_thread = checkpoint_thread_id(session_id, self.user_id, self.tenant_id)
        content_type, content = self.manager.require_saver().serde.dumps_typed({
            "type": "forked", "source_session_id": parent_id, "source_event_id": event_id,
            "messages": messages,
        })
        await conn.execute("""
            INSERT INTO nexusmind_session_events(owner_thread,turn_id,content_type,content)
            VALUES (%s,%s,%s,%s)
        """, (owner_thread, uuid4().hex, content_type, content))

    async def partial_answer(self, session_id: str, run_id: str) -> str:
        saver = self.manager.require_saver()
        owner_thread = checkpoint_thread_id(session_id, self.user_id, self.tenant_id)
        async with self.manager.pool.connection() as conn:
            rows = await (await conn.execute("""
                SELECT event.content_type, event.content FROM nexusmind_session_events event
                JOIN nexusmind_session_registry owner ON owner.session_id=%s
                    AND owner.user_id=%s AND owner.tenant_id=%s AND owner.status='active'
                WHERE event.owner_thread=%s AND event.turn_id=%s ORDER BY event.event_id
            """, (session_id, self.user_id, self.tenant_id, owner_thread, run_id))).fetchall()
        chunks = []
        for row in rows:
            event = saver.serde.loads_typed((row["content_type"], bytes(row["content"])))
            if event.get("type") == "answer":
                chunks.append(event.get("content", ""))
        return "".join(chunks)

    async def record_stream(self, frames, query: str):
        """Use the server-issued session ID and commit frames before yielding."""
        session_id = None
        turn_id = uuid4().hex
        finished = False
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
                        frame = f"id: {sequence}\n{frame}"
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
