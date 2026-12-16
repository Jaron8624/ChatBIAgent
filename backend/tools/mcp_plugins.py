"""Deployment-owned allowlists for external MCP plugins."""
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

_console_tenant = ContextVar("mcp_console_tenant", default=None)


@contextmanager
def plugin_console_scope(user_id: int, tenant: str):
    token = _console_tenant.set(tenant if user_id > 0 else None)
    try:
        yield
    finally:
        _console_tenant.reset(token)


class MCPPlugin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_-]*$")
    title: str = Field(min_length=1, max_length=100)
    enabled: bool = False
    tenants: tuple[str, ...]
    tools: tuple[str, ...]
    parallel_reads: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_scope(self):
        if not self.tenants or not self.tools:
            raise ValueError("plugin requires explicit tenant and tool allowlists")
        for name in (*self.tenants, *self.tools):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", name):
                raise ValueError("invalid plugin scope entry")
        if not set(self.parallel_reads).issubset(self.tools):
            raise ValueError("parallel_reads must be allowed tools")
        return self


def configured_plugins() -> dict[str, MCPPlugin] | None:
    """An unset manifest keeps the legacy MCP configuration working."""
    raw = os.getenv("MCP_PLUGIN_MANIFEST", "").strip()
    if not raw:
        return None
    entries = TypeAdapter(list[MCPPlugin]).validate_json(raw)
    by_id = {entry.id: entry for entry in entries}
    if len(by_id) != len(entries):
        raise ValueError("duplicate_plugin_id")
    return by_id


def tenant_allowed(tenants: tuple[str, ...] | None) -> bool:
    if tenants is None:
        return True
    console_tenant = _console_tenant.get()
    if console_tenant is not None:
        return console_tenant in tenants
    from core.context_store import require_tool_identity
    try:
        _, tenant, _ = require_tool_identity()
    except PermissionError:
        return False
    return tenant in tenants
