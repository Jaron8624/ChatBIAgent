"""Bounded, request-scoped model routing and native/JSON tool proposal normalization.

The provider client only proposes actions. ReAct and MCP independently validate
and authorize them before dispatch. Circuit state is process-local (not an
authorization decision and not a distributed quota).
"""
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import asyncio
import hashlib
import json
import math
import os
import random
import re
from threading import Lock
from time import monotonic, time

from infra.agent_runtime import active, reserve_model, LimitExceeded
from infra.lifecycle import phase


@dataclass
class Circuit:
    failures: int = 0
    until: float = 0
    epoch: int = 0
    probing: bool = False
    inflight: int = 0


_failures: dict[tuple, Circuit] = {}
_guard = Lock()
_THRESHOLD = 3
_COOLDOWN = 20.0
_MAX_CIRCUITS = 512


class CircuitOpen(ConnectionError):
    """The endpoint/model is cooling down or another half-open probe owns it."""


def transient(exc):
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status in {408, 429, 500, 502, 503, 504}
    import httpx
    return isinstance(exc, (
        TimeoutError, ConnectionError, httpx.ConnectError, httpx.ConnectTimeout,
        httpx.ReadError, httpx.ReadTimeout, httpx.WriteError, httpx.WriteTimeout,
        httpx.RemoteProtocolError, httpx.PoolTimeout,
    )) or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}


def _retry_after(exc):
    headers = getattr(getattr(exc, "response", None), "headers", None) or getattr(exc, "headers", None)
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
        try:
            delay = float(value)
        except (TypeError, ValueError):
            delay = parsedate_to_datetime(value).timestamp() - time()
        return max(0.0, delay) if math.isfinite(delay) else 0.0
    except (AttributeError, TypeError, ValueError, OverflowError):
        return 0.0


def _model_key(model):
    endpoint = str(getattr(model, "openai_api_base", "") or "")
    name = str(getattr(model, "model_name", "") or getattr(model, "model", "unknown"))
    # Different credentials may have different quota. Never keep or report the
    # credential itself; only a one-way fingerprint separates local circuits.
    secret = getattr(model, "openai_api_key", None)
    raw = secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret or "")
    return endpoint, name, hashlib.sha256(raw.encode()).hexdigest()[:16]


def _admit(key):
    with _guard:
        state = _failures.get(key)
        if state is None:
            if len(_failures) >= _MAX_CIRCUITS:
                # Eviction only for an idle closed circuit: never bypass a live
                # cooldown/half-open owner by deleting its record.
                removable = next((k for k, c in _failures.items() if not c.until and not c.inflight), None)
                if removable is None:
                    raise CircuitOpen("model_circuit_capacity")
                _failures.pop(removable, None)
            state = _failures[key] = Circuit()
        now = monotonic()
        if state.probing or state.until > now:
            raise CircuitOpen("model_circuit_open")
        probe = bool(state.until)
        if probe:
            state.probing = True
        state.inflight += 1
        return state, state.epoch, probe


def _settle(key, lease, *, status, exc=None):
    state, epoch, probe = lease
    with _guard:
        state.inflight -= 1
        if _failures.get(key) is not state or state.epoch != epoch:
            # An overlapping attempt admitted before opening the circuit cannot
            # close/extend the newer generation with a stale success/failure.
            return
        if status == "success":
            state.failures, state.until, state.probing = 0, 0, False
        elif status == "transient":
            state.failures += 1
            rate_limit = getattr(exc, "status_code", None) == 429
            retry_after = _retry_after(exc)
            if probe or rate_limit or retry_after > 0 or state.failures >= _THRESHOLD:
                state.until = monotonic() + max(_COOLDOWN, retry_after)
                state.epoch += 1
            state.probing = False
        elif probe:
            # Cancellation or a request-specific permanent failure is not
            # evidence that the endpoint recovered; allow a fresh probe after
            # cooling down, not an unbounded wave of failing callers.
            state.until = monotonic() + _COOLDOWN
            state.epoch += 1
            state.probing = False


def _usage(value):
    metadata = getattr(value, "usage_metadata", None)
    if not isinstance(metadata, dict) or not metadata:
        response = getattr(value, "response_metadata", None)
        metadata = (response or {}).get("token_usage") or (response or {}).get("usage") if isinstance(response, dict) else None
    if not isinstance(metadata, dict):
        return None

    def number(*names):
        for name in names:
            v = metadata.get(name)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0:
                return int(v)
        return None

    result = (number("input_tokens", "prompt_tokens"), number("output_tokens", "completion_tokens"),
              number("total_tokens"))
    return result if any(v is not None for v in result) else None


async def _record_usage(model, usage, status, reserved_tokens):
    # UsageCallback collects the independent Harness/telemetry evidence.
    # The route records actual provider usage against request-local reservation
    # accounting once per attempt, including unknown failed/cancelled calls.
    from infra.agent_runtime import record_model_usage
    parts = usage or (None, None, None)
    await record_model_usage(model=_model_key(model)[1], input_tokens=parts[0], output_tokens=parts[1],
                             total_tokens=parts[2], status=status, reserved_tokens=reserved_tokens)


@asynccontextmanager
async def _scope_deadline():
    cursor = active.get()
    remaining = None
    while cursor:
        value = cursor.remaining()
        remaining = value if remaining is None else min(value, remaining)
        cursor = cursor.parent
    if remaining is None:
        yield
        return
    if remaining <= 0:
        raise LimitExceeded("model_scope_deadline")
    async with asyncio.timeout(remaining) as timer:
        try:
            yield
        except asyncio.CancelledError:
            # asyncio.timeout converts its own cancellation only on exit; a
            # user cancellation must remain cancellation, never a retry.
            if not timer.expired():
                raise
            raise LimitExceeded("model_scope_deadline") from None


def _reserve_options(model, messages, schemas, kwargs):
    opts = dict(kwargs)
    scope = active.get()
    reserve = 0
    input_estimate = None
    if scope:
        input_estimate = len(json.dumps(
            [messages, schemas, kwargs], default=str, ensure_ascii=False
        ).encode())
    if scope and scope.token_limit:
        cap = min(2048, int(opts.get("max_tokens") or getattr(model, "max_tokens", None) or 2048))
        if cap <= 0:
            raise ValueError("invalid_max_tokens")
        opts["max_tokens"] = cap
        reserve = 256 + cap + input_estimate
    return opts, reserve, input_estimate


class Route:
    def __init__(self, primary, spare=None, schemas=None, binding_options=None):
        self.primary = primary
        self.spare = spare if spare is not None and _model_key(spare) != _model_key(primary) else None
        self.schemas = schemas
        self.binding_options = binding_options or {}

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def bind_tools(self, schemas, **options):
        return Route(self.primary, self.spare, schemas, options)

    async def _run(self, messages, stream, kwargs):
        choices = (self.primary, self.spare or self.primary)
        last_error = None
        for index, model in enumerate(choices):
            key = _model_key(model)
            try:
                lease = _admit(key)
            except CircuitOpen as exc:
                last_error = last_error or exc
                continue
            sent = False
            actual = None
            invoked = False
            try:
                # A rejected model budget or unsupported binding consumes no
                # provider attempt and cannot poison the model's circuit.
                opts, amount, estimate = _reserve_options(model, messages, self.schemas, kwargs)
                if self.schemas:
                    bind = getattr(model, "bind_tools", None)
                    if not callable(bind):
                        raise NotImplementedError("native_tools_not_supported")
                    client = bind(self.schemas, **self.binding_options)
                else:
                    client = model
                await reserve_model(amount, input_estimate=estimate)
                async with _scope_deadline():
                    invoked = True
                    with phase("model_fallback" if index else "model_attempt"):
                        if stream:
                            async with aclosing(client.astream(messages, **opts)) as chunks:
                                async for chunk in chunks:
                                    met = _usage(chunk)
                                    if met is not None:
                                        # LangChain usage on stream chunks is
                                        # additive. Missing components stay unknown.
                                        if actual is None:
                                            actual = met
                                        else:
                                            actual = tuple(None if a is None or b is None else a+b
                                                           for a,b in zip(actual,met))
                                    sent = True
                                    yield chunk
                        else:
                            response = await client.ainvoke(messages, **opts)
                            actual = _usage(response)
            except BaseException as exc:
                retryable = invoked and isinstance(exc, Exception) and transient(exc)
                _settle(key, lease, status="transient" if retryable else "abandoned", exc=exc)
                if invoked:
                    status = "cancelled" if isinstance(exc, (asyncio.CancelledError, GeneratorExit)) else "failed"
                    await _record_usage(model, actual, status, amount)
                # A partially delivered stream is an irrecoverable attempt at
                # this level. Never append another provider's text/tool deltas.
                if sent or not retryable or index:
                    raise
                last_error = exc
                if self.spare is None:
                    # The rate-limit circuit owns cooldown. Do not sleep and
                    # retry the same model sooner than Retry-After.
                    delay = max(random.uniform(.15,.30), _retry_after(exc))
                    if getattr(exc, "status_code", None) == 429 or delay > 2.0:
                        raise
                    await asyncio.sleep(delay)
                continue
            _settle(key, lease, status="success")
            # Accounting failure is a fail-closed local error, outside the
            # provider retry handler; never repeat a completed invocation.
            await _record_usage(model, actual, "success", amount)
            if not stream:
                yield response
            return
        raise last_error or CircuitOpen("model_circuit_open")

    async def ainvoke(self, messages, **kwargs):
        async with aclosing(self._run(messages, False, kwargs)) as result:
            return await anext(result)

    def astream(self, messages, **kwargs):
        return self._run(messages, True, kwargs)


def _native_schemas(tools):
    names = {t.name for t in tools}
    if len(names) != len(tools):
        raise ValueError("duplicate_tool_registry_name")
    aliases = {}
    schemas = []
    for t in tools:
        # OpenAI-compatible function names cannot contain MCP's ':' namespace.
        alias = t.name
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", alias):
            alias = re.sub(r"[^a-zA-Z0-9_-]", "_", t.name)[:38] + "_" + hashlib.sha256(t.name.encode()).hexdigest()[:20]
            while alias in names or alias in aliases:
                alias = "_" + hashlib.sha256(alias.encode()).hexdigest()[:60]
        aliases[alias] = t.name
        schemas.append({"type": "function", "function": {
            "name": alias, "description": t.description, "parameters": t.input_schema
        }})
    return aliases, schemas


def _unsupported(exc):
    if isinstance(exc, NotImplementedError):
        return True
    if getattr(exc, "status_code", None) not in (400, 422):
        return False
    # Invalid function schema, argument mismatch, auth and arbitrary HTTP400
    # are not capability errors. Explicit incompatibility permits auto JSON.
    msg = str(exc).lower()
    if "schema" in msg or "invalid function" in msg or "invalid argument" in msg:
        return False
    return "tool" in msg and any(needle in msg for needle in (
        "does not support", "not supported", "unsupported", "not implemented",
        "tool calling is disabled", "tool use is disabled",
    ))


async def choose(model, tools, messages, parse, *, native_system=None):
    """Return one normalized proposal; only auto-mode capability failure falls back."""
    mode = os.getenv("AGENT_TOOL_MODE", "auto").lower()
    if mode not in {"auto", "native", "json"}:
        raise RuntimeError("invalid_agent_tool_mode")
    bind = getattr(model, "bind_tools", None)
    if mode == "native" and tools and not callable(bind):
        raise NotImplementedError("native_tools_not_supported")
    if mode != "json" and tools and callable(bind):
        aliases, schemas = _native_schemas(tools)
        try:
            native_messages = list(messages)
            if native_messages and isinstance(native_messages[0], tuple) and native_messages[0][0] == "system":
                native_messages[0] = ("system", (native_system if native_system is not None else native_messages[0][1]) +
                    "\n工具调用只能通过接口提供的函数，不要混入 JSON 动作或说明。仅最终回答输出 final JSON。")
            response = await bind(schemas).ainvoke(native_messages)
        except Exception as exc:
            if mode != "auto" or not _unsupported(exc):
                raise
        else:
            if getattr(response, "invalid_tool_calls", None):
                raise ValueError("invalid_native_tool_calls")
            calls = getattr(response, "tool_calls", None) or []
            raw_calls = (getattr(response, "additional_kwargs", None) or {}).get("tool_calls")
            if raw_calls and (not isinstance(raw_calls, list) or len(raw_calls) != len(calls)):
                raise ValueError("unparsed_native_tool_calls")
            if calls:
                content = getattr(response, "content", None)
                if content not in (None, "", []):
                    raise ValueError("mixed_native_text_and_tools")
                normalized = []
                ids = set()
                for c in calls:
                    if not isinstance(c, dict) or c.get("name") not in aliases or not isinstance(c.get("args"), dict):
                        raise ValueError("invalid_native_tool_call")
                    call_id = c.get("id")
                    if call_id:
                        if not isinstance(call_id, str) or call_id in ids:
                            raise ValueError("duplicate_native_call_id")
                        ids.add(call_id)
                    normalized.append({"tool": aliases[c["name"]], "args": c["args"]})
                return (dict(action="tool", **normalized[0]) if len(normalized) == 1
                        else dict(action="parallel_tools", calls=normalized))
            # A native-capable provider may return final JSON. If it returns
            # JSON tool actions, normalize through the identical validator.
            decision = parse(response.content)
            if mode == "native" and isinstance(decision, dict) and decision.get("action") in ("tool", "parallel_tools"):
                raise ValueError("native_mode_requires_function_call")
            return decision
    return parse((await model.ainvoke(messages)).content)
