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

    async def page(self, session_id: str, after: int, limit: int) -> dict | None:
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
                FROM nexusmind_session_events WHERE owner_thread=%s AND event_id>%s
                ORDER BY event_id LIMIT %s
            """, (owner_thread, after, limit + 1))).fetchall()
        events = [{"id": row["event_id"], "turn_id": row["turn_id"],
                   "created_at": row["created_at"].isoformat(),
                   "event": saver.serde.loads_typed((row["content_type"], bytes(row["content"])))}
                  for row in rows[:limit]]
        return {"version": 1, "events": events, "has_more": len(rows) > limit,
                "after": events[-1]["id"] if events else after}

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
