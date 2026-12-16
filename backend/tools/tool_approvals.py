"""Short-lived, one-use approvals for reviewed console actions only."""
import hashlib
import json
import os
import secrets
import time
from collections import OrderedDict
from fnmatch import fnmatchcase
from threading import Lock

from infra.access_control import DANGEROUS_OPERATIONS


class ToolApprovals:
    def __init__(self):
        self.patterns = tuple(p.strip() for p in os.getenv("MCP_APPROVAL_TOOLS", "").split(",") if p.strip())
        self.release = os.getenv("MCP_APPROVAL_RELEASE", "").strip()
        self.pending = OrderedDict()
        self.lock = Lock()

    def required(self, name):
        return (name.rsplit(":", 1)[-1] in DANGEROUS_OPERATIONS
                or any(fnmatchcase(name, p) for p in self.patterns))

    async def check(self, principal, name, revision, arguments, token, contract):
        """Only share tickets within an explicitly versioned deployment."""
        encoded = json.dumps([self.release, principal, name, revision, arguments, contract], sort_keys=True,
                             allow_nan=False, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).digest()
        if self.release:
            return await self._shared(digest, token)
        with self.lock:
            now = time.monotonic()
            if token is None:
                ticket = secrets.token_urlsafe(32)
                self.pending[ticket] = (now + 300, digest)
                if len(self.pending) > 256:
                    self.pending.popitem(last=False)
                return False, ticket
            if isinstance(token, str):
                expires, expected = self.pending.pop(token, (0, b""))
                if expires > now and secrets.compare_digest(expected, digest):
                    return True, None
            return False, None

    @staticmethod
    async def _shared(digest, token):
        from infra.postgresql_client import get_postgresql_client
        if token is not None and (not isinstance(token, str) or len(token) != 43):
            return False, None
        ticket = secrets.token_urlsafe(32) if token is None else token
        key = hashlib.sha256(ticket.encode()).digest()
        db = await get_postgresql_client()
        async with db.pool.acquire(timeout=5) as conn:
            if token is None:
                async with conn.transaction():
                    await conn.execute("DELETE FROM mcp_pending_approvals WHERE expires_at <= now()")
                    await conn.execute(
                        "INSERT INTO mcp_pending_approvals(ticket_hash, binding, expires_at) "
                        "VALUES ($1, $2, clock_timestamp() + interval '5 minutes')", key, digest)
                return False, ticket
            # One winner even when several replicas receive the same request.
            # Commit before dispatch. An ambiguous failure requires fresh review.
            used = await conn.fetchval(
                "DELETE FROM mcp_pending_approvals WHERE ticket_hash=$1 AND binding=$2 "
                "AND expires_at > clock_timestamp() RETURNING true", key, digest)
            return bool(used), None
