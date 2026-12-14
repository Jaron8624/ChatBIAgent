"""Poll explicitly authorized queues and use the same durable turn entry as SSE."""
import asyncio
from contextlib import aclosing
import logging

from infra.async_io import run_blocking
from infra.graph_checkpointer import get_graph_checkpointer_manager
from infra.session_inbox import InboxConflict, background_dispatch

logger = logging.getLogger(__name__)


async def next_candidate(manager=None):
    if manager is None:
        manager = get_graph_checkpointer_manager()
    async with manager.pool.connection() as conn, conn.transaction():
        cursor = await conn.execute("""
            WITH next_poll AS (
                SELECT policy.session_id, registry.user_id, registry.tenant_id, head.input_id
                FROM nexusmind_inbox_policy policy
                JOIN nexusmind_session_registry registry USING (session_id)
                JOIN LATERAL (
                    SELECT input_id FROM nexusmind_session_inbox
                    WHERE owner_thread=policy.owner_thread AND status='queued'
                    ORDER BY position LIMIT 1
                ) head ON TRUE
                WHERE registry.status='active' AND NOT policy.paused
                  AND policy.background_until > NOW() AND policy.poll_after <= NOW()
                ORDER BY policy.poll_after, policy.session_id LIMIT 1
                FOR UPDATE OF policy SKIP LOCKED
            )
            UPDATE nexusmind_inbox_policy policy SET poll_after=NOW()+INTERVAL '15 seconds'
            FROM next_poll WHERE policy.session_id=next_poll.session_id
            RETURNING next_poll.*
        """)
        return await cursor.fetchone()


async def dispatch(candidate, chat_stream):
    from governance.service import get_governance
    from memory.session_recovery import get_session_manager

    user_id, tenant_id = candidate["user_id"], candidate["tenant_id"]
    session_id = candidate["session_id"]
    session = await (await get_session_manager()).resume_session(session_id, user_id, tenant_id)
    if session is None or session.state.get("run_status") not in {None, "completed"}:
        return
    # The trusted identity is inferred from the stored session owner and the
    # explicitly enabled grant. Never synthesize an admin role or replay tokens.
    await run_blocking(lambda: get_governance().context(tenant_id, user_id, session_id=session_id))
    token = background_dispatch.set(True)
    try:
        response = await chat_stream(
            {"session_id": session_id, "queued_input_id": candidate["input_id"]},
            {"user_id": user_id, "tenant_id": tenant_id},
        )
        async with aclosing(response.body_iterator) as events:
            async for _ in events:
                pass
    finally:
        background_dispatch.reset(token)


async def run_background_queue(chat_stream):
    while True:
        candidate = None
        try:
            candidate = await next_candidate()
            if candidate:
                async with asyncio.timeout(180):
                    await dispatch(candidate, chat_stream)
        except (InboxConflict, PermissionError):
            pass  # The durable poll cooldown avoids repeatedly claiming a blocked queue.
        except Exception as exc:
            # Do not log submitted prompts or model payloads from this worker.
            logger.warning("Session background dispatch skipped: %s", type(exc).__name__)
        await asyncio.sleep(1 if candidate else 2)
