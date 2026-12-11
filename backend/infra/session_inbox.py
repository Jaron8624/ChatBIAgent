"""Durable next-turn inputs. Only the session owner can submit or dispatch."""
from infra.graph_checkpointer import checkpoint_thread_id, get_graph_checkpointer_manager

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

    async def transition(self, input_id, *, start):
        async with self.manager.pool.connection() as conn, conn.transaction():
            await self._transition(conn, input_id, start=start)

    async def claim(self, conn, input_id):
        """Claim inside the same transaction that publishes the active run."""
        await self._transition(conn, input_id, start=True)

    async def _transition(self, conn, input_id, *, start):
        await self._verify(conn, write=True)
        if start:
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
