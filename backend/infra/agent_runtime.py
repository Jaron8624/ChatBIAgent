"""Owner-scoped turn admission, durable budgets and the public event projection.

The existing LangGraph graph, session lock and business policy remain the authority.
A scope never grants a tool merely because it appears in a model response.
"""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from threading import RLock
from time import monotonic, time
from typing import Optional
from urllib.parse import quote


def _profiles():
    data = json.loads(Path(__file__).with_name("agent_profiles.json").read_text("utf8"))
    if not isinstance(data, dict) or "main" not in data:
        raise ValueError("invalid_agent_registry")
    for name, entry in data.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ValueError("invalid_agent_profile")
        tools = entry.get("tools")
        if not isinstance(tools, list) or any(not isinstance(v, str) or not v for v in tools):
            raise ValueError("invalid_agent_tools")
        for field_name in ("calls", "models", "seconds"):
            if type(entry.get(field_name)) is not int or entry[field_name] <= 0:
                raise ValueError("invalid_agent_budget")
        for field_name in ("context_tokens", "result_tokens", "token_limit"):
            if field_name in entry and (type(entry[field_name]) is not int or entry[field_name] < 0):
                raise ValueError("invalid_agent_budget")
        kind = entry.get("kind", "main" if name == "main" else "subagent")
        if kind != ("main" if name == "main" else "subagent"):
            raise ValueError("invalid_agent_kind")
    return data


PROFILES = _profiles()
active = ContextVar("agent_scope", default=None)
_dispatch = ContextVar("current_dispatch", default=None)


class LimitExceeded(RuntimeError):
    pass


def _nonnegative(value):
    return value if type(value) is int and value >= 0 else None


@dataclass
class Scope:
    role: str
    parent: "Scope | None" = None
    started: float = field(default_factory=monotonic)
    deadline_epoch: float | None = None
    calls: int = 0
    models: int = 0
    # Conservative reservation, not provider usage or cost.
    tokens: int = 0
    overrun_tokens: int = 0
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    actual_total_tokens: int = 0
    usage_records: int = 0
    missing_usage: int = 0
    missing_cost: int = 0
    estimated_cost: float = 0.0
    outcomes: dict = field(default_factory=dict)
    hits: int = 0
    cache: dict = field(default_factory=dict)
    lock: RLock = field(default_factory=RLock)
    generation: int = 0
    ledger: object = None
    closed: bool = False
    session_id: str | None = None
    token_limit: int = field(default_factory=lambda: max(0, int(os.getenv("TURN_TOKEN_LIMIT", "0"))))

    def __post_init__(self):
        self.deadline_epoch = time() + self.profile["seconds"]
        if self.parent:
            self.deadline_epoch = min(self.deadline_epoch, self.parent.deadline_epoch)
            self.token_limit = int(self.profile.get("token_limit", self.token_limit))
            self.session_id = self.parent.session_id
        # Root's one reentrant lock serializes admission across all descendants.
        if self.parent:
            self.lock = self.parent.root.lock

    @property
    def root(self):
        scope = self
        while scope.parent:
            scope = scope.parent
        return scope

    @property
    def profile(self):
        return PROFILES[self.role]

    @property
    def identity(self):
        from governance.context import current
        ctx = current()
        if ctx is None:
            return None
        from hashlib import sha256
        policy = sha256(json.dumps(ctx.policy, sort_keys=True, default=str,
                                   ensure_ascii=False).encode()).hexdigest()
        return (ctx.tenant, ctx.user_id, ctx.domain, ctx.project, ctx.team,
                ctx.role, ctx.policy_hash, policy, self.root.session_id)

    def remaining(self):
        return max(0.0, min(self.profile["seconds"] - (monotonic() - self.started),
                            self.deadline_epoch - time()))

    def _chain(self):
        node = self
        while node:
            yield node
            node = node.parent

    def _check(self, tool=None, reserve=0, input_estimate=None):
        if self.closed:
            raise LimitExceeded("turn_closed")
        if self.remaining() <= 0:
            raise LimitExceeded("turn_timeout")
        p = self.profile
        if tool is not None:
            if "*" not in p["tools"] and tool not in p["tools"]:
                raise PermissionError("agent_tool_denied")
            if self.calls >= p["calls"]:
                raise LimitExceeded("tool_budget")
        else:
            cap = p.get("context_tokens", 0)
            if cap and (input_estimate if input_estimate is not None else reserve) > cap:
                raise LimitExceeded("agent_context_budget")
            if self.models >= p["models"] or (self.token_limit and self.tokens + self.overrun_tokens + reserve > self.token_limit):
                raise LimitExceeded("model_budget")

    def check_tool(self, name):
        """Non-consuming role and already-exhausted budget check for preflight."""
        with self.root.lock:
            for scope in self._chain():
                scope._check(name)

    def admit(self, tool=None, reserve=0, *, input_estimate=None):
        if _nonnegative(reserve) is None or (input_estimate is not None and _nonnegative(input_estimate) is None):
            raise ValueError("invalid_reservation")
        with self.root.lock:
            chain = list(self._chain())
            # No scope is charged until every ancestor authorizes the operation.
            for scope in chain:
                scope._check(tool, reserve, input_estimate)
            for scope in chain:
                scope.calls += int(tool is not None)
                scope.models += int(tool is None)
                scope.tokens += reserve

    def invalidate(self):
        root = self.root
        with root.lock:
            root.cache.clear()
            root.generation += 1

    def usage(self, model, in_tokens, out_tokens, total, status, reserved_tokens=None):
        del model  # Model identity is tracked by the existing UsageCallback.
        a, b, c = map(_nonnegative, (in_tokens, out_tokens, total))
        if c is None and a is not None and b is not None:
            c = a + b
        # Never pretend an absent or failed response has zero token cost.
        unknown = c is None or a is None or b is None
        reservation = _nonnegative(reserved_tokens)
        # Every admitted attempt keeps its conservative reservation. A known
        # overrun is added on top, not netted against other in-flight attempts.
        # Older callers without an attempt reservation are conservatively
        # charged their full known total.
        known_lower_bound = max(c or 0, (a or 0) + (b or 0))
        extra = max(0, known_lower_bound - (reservation or 0))
        from infra.llm_usage import _number
        input_price = _number(os.getenv("LLM_INPUT_USD_PER_1K"))
        output_price = _number(os.getenv("LLM_OUTPUT_USD_PER_1K"))
        cost_unknown = a is None or b is None or input_price is None or output_price is None
        with self.root.lock:
            for scope in self._chain():
                scope.usage_records += 1
                scope.missing_usage += int(unknown)
                scope.missing_cost += int(cost_unknown)
                scope.actual_input_tokens += a or 0
                scope.actual_output_tokens += b or 0
                scope.actual_total_tokens += c or 0
                scope.overrun_tokens += extra
                if not cost_unknown:
                    scope.estimated_cost += (a * input_price + b * output_price) / 1000
                label = status if status in {"success", "failed", "cancelled", "timeout"} else "unknown"
                scope.outcomes[label] = scope.outcomes.get(label, 0) + 1

    def snapshot(self):
        root = self.root
        with root.lock:
            unrecorded = max(0, root.models - root.usage_records)
            return {
                "version": 2,
                "calls": root.calls, "models": root.models, "tokens": root.tokens,
                "reserved_tokens": root.tokens, "overrun_tokens": root.overrun_tokens,
                "charged_tokens": root.tokens + root.overrun_tokens, "token_limit": root.token_limit,
                "deadline_epoch": root.deadline_epoch,
                "provider_input_tokens": root.actual_input_tokens,
                "provider_output_tokens": root.actual_output_tokens,
                "provider_total_tokens": root.actual_total_tokens,
                "usage_records": root.usage_records,
                "missing_usage": root.missing_usage,
                "unrecorded_attempts": unrecorded,
                "missing_cost": root.missing_cost,
                "usage_complete": root.models == root.usage_records and root.missing_usage == 0,
                "cost_complete": root.models == root.usage_records and root.missing_cost == 0,
                "estimated_cost": round(root.estimated_cost, 10),
                "outcomes": dict(root.outcomes), "cache_hits": root.hits,
            }

    async def persist(self):
        if self.root.ledger:
            await self.root.ledger()


@contextmanager
def turn(role="main"):
    parent = active.get()
    if role not in PROFILES or (parent and (role == "main" or parent.role != "main")):
        raise PermissionError("invalid_agent_scope")
    # Do not allow an unowned child to be launched as a top-level request.
    if parent is None and role != "main":
        raise PermissionError("invalid_agent_scope")
    scope = Scope(role, parent)
    token = active.set(scope)
    try:
        yield scope
    finally:
        with scope.root.lock:
            scope.closed = True
        active.reset(token)


async def reserve_tool(name):
    scope = active.get()
    if scope:
        scope.admit(name)
        await scope.persist()


@contextmanager
def tool_execution(name, effect, *, admitted=False):
    scope = active.get()
    if scope:
        if not admitted:
            scope.admit(name)
        if effect != "read_only":
            scope.invalidate()
    marker = _dispatch.set(name)
    try:
        yield
    finally:
        _dispatch.reset(marker)
        if scope and effect != "read_only":
            scope.invalidate()


def _stamps(files):
    try:
        if any(os.path.exists(str(f) + "-wal") or os.path.exists(str(f) + "-journal") for f in files):
            return None
        return tuple((str(f), os.stat(f).st_mtime_ns, os.stat(f).st_size) for f in files)
    except OSError:
        return None


def read_sql(sql, files, execute):
    """Called after policy/SQL verification; cache deterministic successful reads only."""
    import re
    scope = active.get()
    if not scope:
        return execute(sql)
    if _dispatch.get() != "execute_sql":
        scope.admit("execute_sql")
    if os.getenv("TURN_SQL_CACHE", "1") != "1" or re.search(
        r"random|current_|date|time|changes|last_insert|pragma|sqlite_|julianday|unixepoch|strftime|\bnow\b|load_extension",
        sql, re.I
    ):
        return execute(sql)
    stamps = _stamps(files)
    if stamps is None:
        return execute(sql)
    # Every caller has passed the policy first; children may share only the same
    # identity, policy hash, SQL and data-source version within this turn.
    root = scope.root
    key = (root.generation, scope.identity, stamps, sql)
    with root.lock:
        entry = root.cache.get(key)
        if entry and monotonic() < entry[0]:
            root.hits += 1
            if scope is not root:
                scope.hits += 1
            return entry[1]
    value = execute(sql)
    try:
        decoded = json.loads(value)
        valid = isinstance(decoded, dict) and isinstance(decoded.get("rows"), list) and not decoded.get("error")
    except (TypeError, ValueError):
        valid = False
    if valid and len(value) <= 65536 and _stamps(files) == stamps:
        with root.lock:
            if len(root.cache) < 16 and key[0] == root.generation and not root.closed:
                root.cache[key] = (monotonic() + 3, value)
    return value


async def invoke_graph(graph, state, config=None, manager=None):
    """Execute/resume under the caller's shared owner lock and validated policy."""
    from infra.lifecycle import phase
    scope = active.get()
    if not scope:
        raise RuntimeError("turn_required")
    root = scope.root
    thread = (config or {}).get("configurable", {}).get("thread_id", "")
    if manager and ":run:" in thread:
        key = thread + ":reservations"
        previous = await manager.load_session_snapshot(key)
        if previous:
            # Existing v1 reservations remain readable. Only the owner's
            # execution lock can admit the resumed graph.
            with root.lock:
                reserved = int(previous.get("reserved_tokens", previous.get("tokens", 0)))
                root.tokens += reserved
                root.overrun_tokens += int(previous.get("overrun_tokens", max(0,int(previous.get("provider_total_tokens",0))-reserved)))
                root.models += int(previous.get("models", 0))
                root.calls += int(previous.get("calls", 0))
                for key_name, field_name in (
                    ("provider_input_tokens", "actual_input_tokens"),
                    ("provider_output_tokens", "actual_output_tokens"),
                    ("provider_total_tokens", "actual_total_tokens"),
                    ("usage_records", "usage_records"),
                    ("missing_usage", "missing_usage"),
                    ("missing_cost", "missing_cost"),
                ):
                    setattr(root, field_name, getattr(root, field_name) + int(previous.get(key_name, 0)))
                root.estimated_cost += float(previous.get("estimated_cost", 0))
                root.hits += int(previous.get("cache_hits", 0))
                for label, count in previous.get("outcomes", {}).items():
                    root.outcomes[label] = root.outcomes.get(label, 0) + count
                if previous.get("deadline_epoch"):
                    root.deadline_epoch = min(root.deadline_epoch, float(previous["deadline_epoch"]))
                # A resumed request may adopt a stricter limit but cannot widen
                # one which was previously configured.
                cap = int(previous.get("token_limit", 0))
                if cap:
                    root.token_limit = min(root.token_limit, cap) if root.token_limit else cap
        ledger_lock = asyncio.Lock()

        async def checkpoint():
            async with ledger_lock:
                if not await manager.save_session_snapshot(key, root.snapshot()):
                    raise LimitExceeded("reservation_not_saved")
        root.ledger = checkpoint
    try:
        await root.persist()
        remaining = root.remaining()
        if remaining <= 0:
            raise LimitExceeded("turn_timeout")
        with phase("graph_resume" if state is None else "graph_execute"):
            async with asyncio.timeout(remaining):
                if config is None:
                    result = await graph.ainvoke(state)
                else:
                    result = await graph.ainvoke(state, config, durability="sync")
                if isinstance(result, dict):
                    result["execution_budget"] = root.snapshot()
                return result
    finally:
        try:
            # Every async admission saves before side effects; this also captures
            # direct synchronous reads and completed provider usage.
            if root.ledger:
                await root.persist()
        finally:
            root.ledger = None


async def reserve_model(amount, *, input_estimate=None):
    scope = active.get()
    if scope:
        scope.admit(reserve=amount, input_estimate=input_estimate)
        await scope.persist()


async def record_model_usage(*, model, input_tokens, output_tokens, total_tokens, status, reserved_tokens=None):
    scope = active.get()
    if scope:
        scope.usage(model, input_tokens, output_tokens, total_tokens, status, reserved_tokens)
        await scope.persist()


def bind_session(session_id):
    scope = active.get()
    if scope:
        scope.root.session_id = str(session_id)


def budget_snapshot():
    scope = active.get()
    return scope.root.snapshot() if scope else None


def project(thread, entries):
    """Stable event and logical item identifiers; no prefix inference on pagination."""
    projected = []
    for entry in entries:
        turn_id = str(entry["turn_id"])
        event = entry["event"]
        kind = event["type"]
        cursor = int(entry["id"])
        if kind in {"tool_start", "tool_result"} and event.get("call_id"):
            logical = "tool:" + quote(str(event["call_id"]), safe="")
            state = "started" if kind == "tool_start" else event.get("status", "completed")
        elif kind == "answer":
            logical, state = "assistant", "delta"
        elif kind == "user":
            logical, state = "user", "completed"
        elif kind in {"session", "finished", "recovered", "interrupted", "error", "recovery_start", "recovery_interrupted"}:
            logical = "turn"
            state = {"session": "started", "finished": event.get("status", "completed"),
                     "recovered": event.get("status","completed"), "interrupted": "interrupted", "error": "failed", "recovery_start":"resuming", "recovery_interrupted":"interrupted"}[kind]
        else:
            # An event without a stable semantic call ID is itself an item.
            logical, state = "event:" + str(cursor), "recorded"
        projected.append(dict(thread_id=thread, turn_id=turn_id, item_id=str(cursor),
                              logical_item_id=f"{turn_id}:{logical}", cursor=cursor, kind=kind,
                              status=state, terminal=kind in {"finished", "recovered", "interrupted", "recovery_interrupted"},
                              payload=event))
    return projected
