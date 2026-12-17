"""One immutable schema publication per authorized Coordinator fan-out."""
import asyncio
import json
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4

from governance.context import current
from infra.lifecycle import notify

_inbox = ContextVar("coordinator_schema_inbox", default=None)


def _identity():
    from core.context_store import require_tool_identity
    try:
        return require_tool_identity()
    except PermissionError:
        return None


class SchemaChannel:
    def __init__(self):
        self.owner = current()
        self.identity = _identity()
        self.lock = asyncio.Lock()
        self.closed = False
        self.message = None
        self.operation = uuid4().hex

    @contextmanager
    def receive(self, index, worker):
        allowed = worker in {"schema_worker", "data_worker"}
        token = _inbox.set((self, index) if allowed else None)
        try:
            yield
        finally:
            _inbox.reset(token)

    def close(self):
        self.closed = True
        self.message = None

    def check(self):
        if self.closed or current() is not self.owner or _identity() != self.identity:
            raise PermissionError("schema_channel_scope_changed")


async def read_schema(registration, loader):
    """Called only inside the built-in handler, after the full MCP policy checks."""
    from infra.async_io import run_tool
    inbox = _inbox.get()
    if inbox is None:
        return await run_tool(loader)
    channel, index = inbox
    channel.check()
    if not channel.owner or not channel.identity:
        return await run_tool(loader)
    user, tenant, _ = channel.identity
    if (user, tenant) != (channel.owner.user_id, channel.owner.tenant):
        raise PermissionError("schema_channel_identity_mismatch")
    async with channel.lock:
        channel.check()
        if channel.message is not None:
            origin, sender, text = channel.message
            if origin is registration and sender != index:
                notify("schema_channel", "received", channel.operation)
                return text
        text = await run_tool(loader)
        channel.check()
        if channel.message is None and isinstance(text, str) and len(text) <= 262144:
            try:
                payload = json.loads(text)
            except ValueError:
                return text
            if isinstance(payload, dict) and payload and "error" not in payload and all(
                isinstance(item, dict) and isinstance(item.get("columns"), list)
                for item in payload.values()
            ):
                channel.message = (registration, index, text)
                notify("schema_channel", "published", channel.operation)
        return text
