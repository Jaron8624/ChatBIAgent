"""Request-local observation only. Never send prompts, arguments or model outputs."""
import asyncio
import hashlib
import inspect
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4

_sink = ContextVar("agent_event_sink", default=None)
_child = ContextVar("agent_child", default=None)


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
    from infra.tracing import current_trace
    trace = current_trace()
    if trace is not None and hasattr(trace, "lifecycle_counts"):
        label = phase + "." + status
        trace.lifecycle_counts[label] = trace.lifecycle_counts.get(label, 0) + 1
    sink = _sink.get()
    if sink is None:
        return
    token = _sink.set(None)
    try:
        result = sink(Event(phase, status, operation, _child.get(), elapsed_ms))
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
    except BaseException:
        status = "failed"
        raise
    finally:
        notify(name, status, key, round((perf_counter() - start) * 1000, 3))
        if token is not None:
            _child.reset(token)
