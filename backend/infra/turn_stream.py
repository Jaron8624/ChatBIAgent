"""Keep one explicitly authorized, read-only turn alive independently of its SSE subscriber."""
import asyncio
import json
import logging
from contextlib import aclosing

from infra.session_inbox import background_dispatch, background_queue_enabled

log = logging.getLogger(__name__)
_live = set()


async def require_grant(inbox, generation=None):
    if not background_queue_enabled():
        raise PermissionError("background_disabled")
    actual = await inbox.background_generation()
    if actual is None or (generation is not None and generation != actual):
        raise PermissionError("background_grant_changed")
    return actual


async def followable_stream(frames, inbox, generation, *, interval=1.0):
    """The journal owns the data. A slow subscriber can reconnect via its cursor."""
    queue = asyncio.Queue(maxsize=64)
    attached = True
    durable = False

    async def consume():
        nonlocal durable, attached
        token = background_dispatch.set(True)
        try:
            async with aclosing(frames):
                async for frame in frames:
                    if not durable and frame.startswith("id: "):
                        event = json.loads(frame.split("data: ", 1)[1])
                        durable = bool(event.get("type") == "session" and event.get("durable")
                                       and event.get("session_id") == inbox.session_id and event.get("run_id"))
                    if attached:
                        if queue.full():
                            if not durable:
                                raise RuntimeError("subscriber_overflow")
                            attached = False
                        else:
                            queue.put_nowait(frame)
        finally:
            background_dispatch.reset(token)

    async def supervise():
        job = asyncio.create_task(consume())
        try:
            while not job.done():
                done, _ = await asyncio.wait({job}, timeout=interval)
                if not done:
                    await asyncio.wait_for(require_grant(inbox, generation), timeout=4)
            await job
        except (PermissionError, KeyError):
            log.info("Read-only chat grant ended")
        except Exception:
            log.exception("Read-only chat delivery stopped")
        finally:
            if not job.done():
                job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            if attached and not queue.full():
                queue.put_nowait(None)

    task = asyncio.create_task(supervise())
    _live.add(task)
    task.add_done_callback(_live.discard)
    try:
        while not queue.empty() or (attached and not task.done()):
            frame = await queue.get()
            if frame is None:
                return
            yield frame
    finally:
        attached = False
        if not durable and not task.done():
            task.cancel()
