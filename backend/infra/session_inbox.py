"""Durable next-turn inputs. Only the session owner can submit or dispatch."""
from contextvars import ContextVar
import os

from infra.graph_checkpointer import checkpoint_thread_id, get_graph_checkpointer_manager

background_dispatch = ContextVar("background_dispatch", default=False)

def background_queue_enabled():
    return os.getenv("SESSION_BACKGROUND_QUEUE_ENABLED", "true").strip().lower() in {"true", "1", "yes"}


SCHEMA = """
CREATE TABLE IF NOT EXISTS nexusmind_session_inbox (
    position BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    owner_thread TEXT NOT NULL,
    input_id UUID NOT NULL,
    content_type TEXT NOT NULL,
    content BYTEA NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'started', 'canceled')),
    UNIQUE (owner_thread, input_id)
);
CREATE INDEX IF NOT EXISTS idx_nexusmind_inbox_pending
    ON nexusmind_session_inbox(owner_thread, position) WHERE status = 'queued';
CREATE TABLE IF NOT EXISTS nexusmind_inbox_policy (
    session_id VARCHAR(128) PRIMARY KEY REFERENCES nexusmind_session_registry(session_id),
    owner_thread TEXT NOT NULL UNIQUE,
    paused BOOLEAN NOT NULL DEFAULT FALSE,
    background_until TIMESTAMPTZ,
    poll_after TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE nexusmind_inbox_policy ADD COLUMN IF NOT EXISTS stop_generation BIGINT NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS idx_nexusmind_inbox_policy_due
    ON nexusmind_inbox_policy(poll_after) WHERE NOT paused AND background_until IS NOT NULL;
CREATE TABLE IF NOT EXISTS nexusmind_run_instructions (
    position BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    owner_thread TEXT NOT NULL,
    run_id UUID NOT NULL,
    input_id UUID NOT NULL,
    content_type TEXT NOT NULL,
    content BYTEA NOT NULL,
    model_step INTEGER,
    UNIQUE (owner_thread, run_id, input_id)
);
"""


class InboxConflict(ValueError):
    pass


class SessionInbox:
    def __init__(self, session_id, user_id, tenant_id):
        self.session_id = session_id
        self.user_id = user_id
        self.tenant_id = tenant_id
        self.thread = checkpoint_thread_id(session_id, user_id, tenant_id) if user_id > 0 and session_id else None
        self.manager = get_graph_checkpointer_manager()

    async def _verify(self, conn, *, write=False):
        if self.thread is None:
            raise KeyError("session_not_found")
        lock = " FOR UPDATE" if write else " FOR SHARE"
        row = await (await conn.execute(
            "SELECT 1 FROM nexusmind_session_registry WHERE session_id=%s "
            "AND user_id=%s AND tenant_id=%s AND status='active'" + lock,
            (self.session_id, self.user_id, self.tenant_id),
        )).fetchone()
        if row is None:
            raise KeyError("session_not_found")

    def _entry(self, row):
        payload = self.manager.require_saver().serde.loads_typed(
            (row["content_type"], bytes(row["content"])))
        return {"id": str(row["input_id"]), "status": row["status"], **payload}

    async def enqueue(self, input_id, payload):
        content_type, content = self.manager.require_saver().serde.dumps_typed(payload)
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._verify(conn, write=True)
            existing = await (await conn.execute(
                "SELECT input_id, content_type, content, status FROM nexusmind_session_inbox "
                "WHERE owner_thread=%s AND input_id=%s", (self.thread, input_id),
            )).fetchone()
            if existing:
                entry = self._entry(existing)
                if any(entry.get(key) != value for key, value in payload.items()):
                    raise InboxConflict("input_id_conflict")
                return entry
            count = await (await conn.execute(
                "SELECT count(*) AS n FROM nexusmind_session_inbox WHERE owner_thread=%s AND status='queued'",
                (self.thread,),
            )).fetchone()
            if count["n"] >= 20:
                raise InboxConflict("session_inbox_full")
            await conn.execute(
                "INSERT INTO nexusmind_session_inbox (owner_thread,input_id,content_type,content) VALUES (%s,%s,%s,%s)",
                (self.thread, input_id, content_type, content),
            )
        return {"id": str(input_id), "status": "queued", **payload}

    async def pending(self):
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._verify(conn)
            rows = await (await conn.execute(
                "SELECT input_id, content_type, content, status FROM nexusmind_session_inbox "
                "WHERE owner_thread=%s AND status='queued' ORDER BY position", (self.thread,),
            )).fetchall()
        return [self._entry(row) for row in rows]

    async def head(self, input_id):
        pending = await self.pending()
        if not pending or pending[0]["id"] != str(input_id):
            raise InboxConflict("input_is_not_queue_head")
        return pending[0]

    async def policy(self):
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._verify(conn)
            row = await (await conn.execute(
                "SELECT paused, COALESCE(background_until > NOW(), FALSE) AS background "
                "FROM nexusmind_inbox_policy WHERE session_id=%s", (self.session_id,),
            )).fetchone()
        return row or {"paused": False, "background": False}

    async def background_generation(self):
        # A rapid pause/resume must not revive a previous task, even across workers.
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._verify(conn)
            row = await (await conn.execute(
                "SELECT stop_generation FROM nexusmind_inbox_policy WHERE session_id=%s "
                "AND owner_thread=%s AND NOT paused AND background_until > NOW()",
                (self.session_id, self.thread),
            )).fetchone()
        return row["stop_generation"] if row else None

    async def set_policy(self, *, paused=None, background=None):
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._verify(conn, write=True)
            await conn.execute(
                "INSERT INTO nexusmind_inbox_policy(session_id,owner_thread) VALUES (%s,%s) "
                "ON CONFLICT (session_id) DO NOTHING", (self.session_id, self.thread),
            )
            await conn.execute(
                "UPDATE nexusmind_inbox_policy SET paused=COALESCE(%s,paused), poll_after=NOW(), "
                "stop_generation=stop_generation+%s, "
                "background_until=CASE WHEN %s THEN NOW()+INTERVAL '8 hours' "
                "WHEN %s THEN NULL ELSE background_until END WHERE session_id=%s",
                (paused, int(paused is True or background is False), background is True, background is False, self.session_id),
            )
        return await self.policy()

    async def transition(self, input_id, *, start):
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._transition(conn, input_id, start=start)

    async def claim(self, conn, input_id):
        """Claim inside the same transaction that publishes the active run."""
        await self._transition(conn, input_id, start=True)

    async def _transition(self, conn, input_id, *, start):
        await self._verify(conn, write=True)
        if start:
            policy = await (await conn.execute(
                "SELECT paused, background_until > NOW() AS background "
                "FROM nexusmind_inbox_policy WHERE session_id=%s", (self.session_id,),
            )).fetchone()
            if policy and policy["paused"]:
                raise InboxConflict("session_inbox_paused")
            if background_dispatch.get() and (not policy or not policy["background"]):
                raise InboxConflict("background_dispatch_not_authorized")
            head = await (await conn.execute(
                "SELECT input_id FROM nexusmind_session_inbox WHERE owner_thread=%s "
                "AND status='queued' ORDER BY position LIMIT 1", (self.thread,),
            )).fetchone()
            if head is None or str(head["input_id"]) != str(input_id):
                raise InboxConflict("input_is_not_queue_head")
        result = await conn.execute(
            "UPDATE nexusmind_session_inbox SET status=%s WHERE owner_thread=%s AND input_id=%s AND status='queued'",
            ("started" if start else "canceled", self.thread, input_id),
        )
        if result.rowcount != 1:
            raise InboxConflict("input_not_pending")


    async def submit_instruction(self, run_id, input_id, query):
        from infra.graph_checkpointer import SESSION_CHECKPOINT_NS, checkpoint_run_thread_id

        saver = self.manager.require_saver()
        content_type, content = saver.serde.dumps_typed(query)
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._verify(conn, write=True)
            existing = await (await conn.execute(
                "SELECT content_type, content, model_step FROM nexusmind_run_instructions "
                "WHERE owner_thread=%s AND run_id=%s AND input_id=%s",
                (self.thread, run_id, input_id),
            )).fetchone()
            if existing:
                if self._instruction_text(existing) != query:
                    raise InboxConflict("input_id_conflict")
                return {"id": str(input_id), "model_step": existing["model_step"]}
            transaction_saver = type(saver)(conn, serde=saver.serde)
            saved = await transaction_saver.aget_tuple({"configurable": {
                "thread_id": self.thread, "checkpoint_ns": SESSION_CHECKPOINT_NS}})
            state = (saved.checkpoint.get("channel_values", {}).get("session_snapshot", {}).get("state", {})
                     if saved else {})
            if (state.get("run_status") != "running" or state.get("active_run_id") != run_id.hex
                    or state.get("active_thread_id") != checkpoint_run_thread_id(self.thread, run_id.hex)):
                raise InboxConflict("run_not_accepting_instructions")
            count = await (await conn.execute(
                "SELECT count(*) AS n FROM nexusmind_run_instructions WHERE owner_thread=%s AND run_id=%s",
                (self.thread, run_id),
            )).fetchone()
            if count["n"] >= 5:
                raise InboxConflict("run_instruction_limit")
            await conn.execute(
                "INSERT INTO nexusmind_run_instructions (owner_thread,run_id,input_id,content_type,content) "
                "VALUES (%s,%s,%s,%s,%s)", (self.thread, run_id, input_id, content_type, content),
            )
        return {"id": str(input_id), "model_step": None}

    async def instruction_status(self, run_id, input_id):
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._verify(conn)
            row = await (await conn.execute(
                "SELECT model_step FROM nexusmind_run_instructions "
                "WHERE owner_thread=%s AND run_id=%s AND input_id=%s",
                (self.thread, run_id, input_id),
            )).fetchone()
        if row is None:
            return None
        if row["model_step"] is not None:
            return {"status": "assigned", "model_step": row["model_step"]}
        saved = await self.manager.load_session_snapshot(self.thread)
        state = (saved or {}).get("state", {})
        if state.get("active_run_id") != run_id.hex:
            return {"status": "expired"}
        return {"status": "interrupted" if state.get("run_status") == "interrupted" else "pending"}

    def _instruction_text(self, row):
        return self.manager.require_saver().serde.loads_typed((row["content_type"], bytes(row["content"])))

    async def instructions_for_step(self, run_id, model_step):
        """Assign pending input to a stable model boundary before invoking the model."""
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._verify(conn, write=True)
            await conn.execute(
                "UPDATE nexusmind_run_instructions SET model_step=%s "
                "WHERE owner_thread=%s AND run_id=%s AND model_step IS NULL",
                (model_step, self.thread, run_id),
            )
            rows = await (await conn.execute(
                "SELECT content_type,content FROM nexusmind_run_instructions "
                "WHERE owner_thread=%s AND run_id=%s AND model_step<=%s ORDER BY position",
                (self.thread, run_id, model_step),
            )).fetchall()
        return [self._instruction_text(row) for row in rows]
