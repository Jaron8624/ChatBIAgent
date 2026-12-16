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
        self.pending = OrderedDict()
        self.lock = Lock()

    def required(self, name):
        return (name.rsplit(":", 1)[-1] in DANGEROUS_OPERATIONS
                or any(fnmatchcase(name, p) for p in self.patterns))

    def check(self, principal, name, revision, arguments, token):
        """Never store arguments. A restart or a different replica fails closed."""
        encoded = json.dumps([principal, name, revision, arguments], sort_keys=True,
                             allow_nan=False, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).digest()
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
