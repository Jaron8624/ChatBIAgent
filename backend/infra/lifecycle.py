"""Request-local observation only. Never send prompts, arguments or model outputs."""
import asyncio
import hashlib
import inspect
import logging
import math
from threading import RLock
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4

_sink = ContextVar("agent_event_sink", default=None)
_child = ContextVar("agent_child", default=None)
_counter_lock = RLock()
# A phase/status label is a static program enum, not arbitrary model/user text.
# Unknown values remain observable without introducing accidental data egress.
_PHASES = frozenset({
    "session_turn", "session_resume", "session_snapshot_load", "session_save", "session_recover",
    "graph_execute", "graph_resume", "subtask", "schema_channel",
    "model", "model_attempt", "model_fallback", "tool", "tool_call", "tool_dispatch",
    "tool_execution", "tool_validation", "tool_admission", "agent_turn", "agent_scope",
    "compression", "warm_summary", "warm_summary_archive", "warm_summary_adoption",
    "rca_plan", "rca_primary", "rca_fallback", "rca_evidence_query", "rca_synthesize",
})
_STATUSES = frozenset({
    "start", "success", "failed", "cancelled", "timeout", "restored", "unavailable",
    "denied", "blocked", "rejected", "empty", "skipped", "archive_only", "reused", "miss",
    "published", "received", "not_found", "budget_exceeded", "interrupted", "unknown",
})


def child_index():
    return _child.get()


@dataclass(frozen=True, slots=True)
class Event:
    phase: str
    status: str
    operation: str
    child: int | None
    elapsed_ms: float | None = None


@contextmanager
def observe(callback):
    """Attach one trusted synchronous observer to this execution and its children."""
    if not callable(callback) or inspect.iscoroutinefunction(callback):
        raise TypeError("synchronous_observer_required")
    token = _sink.set(callback)
    try:
        yield
    finally:
        _sink.reset(token)


def notify(phase, status, operation, elapsed_ms=None):
    # Never export arbitrary phase/status strings or raw operation identifiers.
    # Hash even valid-looking identifiers; stick to opaque correlation keys.
    phase = phase if isinstance(phase, str) and phase in _PHASES else "other"
    status = status if isinstance(status, str) and status in _STATUSES else "unknown"
    operation = hashlib.sha256(operation.encode()).hexdigest()[:24] if isinstance(operation, str) else ""
    if (not isinstance(elapsed_ms, (int, float)) or isinstance(elapsed_ms, bool)
            or not math.isfinite(elapsed_ms) or elapsed_ms < 0):
        elapsed_ms = None
    child = _child.get()
    child = child if type(child) is int and 0 <= child <= 1024 else None
    try:
        from infra.tracing import current_trace
        trace = current_trace()
    except Exception:
        # Telemetry is a side-effect; its absence must not break execution
        # or suppress the trusted in-process observer.
        trace = None
    if trace is not None and hasattr(trace, "lifecycle_counts"):
        label = phase + "." + status
        with _counter_lock:
            trace.lifecycle_counts[label] = trace.lifecycle_counts.get(label, 0) + 1
    sink = _sink.get()
    if sink is None:
        return
    token = _sink.set(None)
    try:
        result = sink(Event(phase, status, operation, child, elapsed_ms))
        if inspect.iscoroutine(result):
            result.close()
    except (Exception, asyncio.CancelledError) as exc:
        logging.getLogger(__name__).warning("Observer failure (%s)", type(exc).__name__)
    finally:
        _sink.reset(token)


def model_event(run_id, status):
    if run_id is not None:
        notify("model", status, hashlib.sha256(str(run_id).encode()).hexdigest()[:24])


@contextmanager
def phase(name, child=None):
    token = _child.set(child) if child is not None else None
    key = uuid4().hex
    start = perf_counter()
    status = "success"

    def finish(value):
        nonlocal status
        status = value

    try:
        notify(name, "start", key)
        yield finish
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except TimeoutError:
        status = "timeout"
        raise
    except BaseException:
        status = "failed"
        raise
    finally:
        notify(name, status, key, round((perf_counter() - start) * 1000, 3))
        if token is not None:
            _child.reset(token)
