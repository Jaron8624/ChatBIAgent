"""Short-lived, identity-bound precomputation; never a durable history replacement."""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from time import monotonic
import asyncio
import json

_pending = {}
_lock = RLock()
_MAX_PENDING = 8
_TTL = 90
_JOB_DEADLINE = 45


@dataclass(frozen=True)
class Entry:
    length: int
    digest: bytes
    archive_ref: str | None
    task: asyncio.Task
    expiry: float


def fingerprint(prefix, old):
    from core.context_messages import serialize_messages
    # The prefix and historical slice are independently framed. An otherwise
    # identical concatenation with a different fixed-message boundary is invalid.
    value = json.dumps([serialize_messages(prefix), serialize_messages(old)], ensure_ascii=False)
    return sha256(value.encode()).digest()


def _model_identity(model):
    # Model settings, endpoint and credentials may change. Keep only a hash of
    # those settings in the cache key; never emit them in a hook or log.
    def describe(client):
        secret = getattr(client, "openai_api_key", None)
        raw = secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret or "")
        return (type(client).__qualname__, getattr(client, "model_name", None),
                getattr(client, "openai_api_base", None), getattr(client, "temperature", None),
                getattr(client, "model_kwargs", None), getattr(client, "max_tokens", None),
                sha256(raw.encode()).hexdigest())
    primary = getattr(model, "primary", model)
    spare = getattr(model, "spare", None)
    return sha256(json.dumps([describe(primary), describe(spare) if spare is not None else None],
                             ensure_ascii=False, default=str, sort_keys=True).encode()).digest()


def owner(session, model):
    from core.context_store import require_tool_identity
    from governance.context import current
    try:
        identity = require_tool_identity()
    except (RuntimeError, PermissionError, ValueError):
        return None
    ctx = current()
    if identity[-1] != session:
        return None
    if not ctx or not ctx.policy_hash or identity[:2] != (ctx.user_id, ctx.tenant):
        invalidate_identity(identity)
        return None
    try:
        model_key = _model_identity(model)
        effective_policy = sha256(json.dumps(
            ctx.policy, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode()).digest()
    except (TypeError, ValueError):
        invalidate_identity(identity)
        return None
    key = (identity, ctx.domain, ctx.project, ctx.team, ctx.role, ctx.experience,
           ctx.policy_hash, effective_policy, model_key, asyncio.get_running_loop())
    with _lock:
        for previous, entry in list(_pending.items()):
            if previous[0] == identity and previous != key:
                _pending.pop(previous)
                _cancel(entry)
    return key


def _cancel(entry):
    if not entry.task.done():
        loop = entry.task.get_loop()
        if not loop.is_closed():
            loop.call_soon_threadsafe(entry.task.cancel)


def _matches(entry, prefix, old):
    return (entry.expiry > monotonic() and entry.length <= len(old)
            and fingerprint(prefix, old[:entry.length]) == entry.digest)


def can_schedule(key, prefix, old):
    """Discard stale work and reserve capacity before doing another archive write."""
    if not key:
        return False
    with _lock:
        for stale_key, entry in list(_pending.items()):
            if entry.expiry <= monotonic():
                _pending.pop(stale_key, None)
                _cancel(entry)
        existing = _pending.get(key)
        if existing:
            if _matches(existing, prefix, old):
                return False
            _pending.pop(key, None)
            _cancel(existing)
        return len(_pending) < _MAX_PENDING


def schedule(key, prefix, old, job, *, archive_ref=None):
    """Schedule a bounded task after the caller has archived the exact old slice.

    Low-level synthetic tests may omit archive_ref. The production caller
    requires this provenance on adoption; an unarchived entry is never used.
    """
    if not can_schedule(key, prefix, old):
        return False
    digest = fingerprint(prefix, old)
    from infra.lifecycle import phase

    async def run():
        with phase("warm_summary") as finish:
            try:
                async with asyncio.timeout(_JOB_DEADLINE):
                    summary = await job()
                if not isinstance(summary, str) or not summary.strip():
                    finish("failed")
                    return None
                return summary
            except TimeoutError:
                finish("timeout")
            except asyncio.CancelledError:
                raise
            except Exception:
                finish("failed")
            return None

    with _lock:
        if key in _pending or len(_pending) >= _MAX_PENDING:
            return False
        task = asyncio.create_task(run())
        # Even an unexpected observer/telemetry failure cannot leave an
        # unobserved task exception after TTL expiry or session deletion.
        task.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)
        _pending[key] = Entry(len(old), digest, archive_ref, task, monotonic() + _TTL)
        key[-1].call_later(_TTL, expire, key, task)
    return True


def expire(key, task):
    with _lock:
        entry = _pending.get(key)
        if entry and entry.task is task:
            _pending.pop(key)
            _cancel(entry)


def invalidate_identity(identity):
    """Called after the durable session tombstone, including all cached policies."""
    with _lock:
        for key, entry in list(_pending.items()):
            if key[0] == identity:
                _pending.pop(key)
                _cancel(entry)


def take(key, prefix, old, *, require_archive=False):
    """Consume an exact prefix once; pending/invalid/expired entries are discarded."""
    with _lock:
        entry = _pending.pop(key, None)
    if entry:
        task = entry.task
        if (_matches(entry, prefix, old) and (entry.archive_ref or not require_archive)
                and task.done() and not task.cancelled()):
            try:
                summary = task.result()
            except Exception:
                summary = None
            if summary:
                # The foreground has separately stored the entire current slice.
                # Reusing the older summary for its exact prefix cannot change its
                # canonical history or the current archive reference.
                return summary, old[entry.length:]
        _cancel(entry)
    return "", old

