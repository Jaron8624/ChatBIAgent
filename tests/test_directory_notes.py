"""Deployment notes must never select the business domain or grant access."""

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from governance import policy
from governance.service import GovernanceService
from harness.store import HarnessStore


class DirectoryNotes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        env = patch.dict(os.environ, BUSINESS_INSTRUCTION_ROOT=str(self.root))
        env.start()
        self.addCleanup(env.stop)
        store = HarnessStore("sqlite:///" + str(self.root / "test.db"))
        self.addCleanup(store.engine.dispose)
        self.service = GovernanceService(store)
        for tenant in ("A", "B"):
            self.service.create_domain(tenant, "commerce", 7, {
                "projects": {"sales": {}, "Sales": {}}, "denied_tools": ["edit"]
            })
        self.tenant = self.root / hashlib.sha256(b"A").hexdigest()
        self.domain = self.tenant / b"commerce".hex()
        self.project = self.domain / b"sales".hex()
        self.project.mkdir(parents=True)
        for i, folder in enumerate((self.root, self.tenant, self.domain, self.project)):
            (folder / "AGENTS.md").write_text(f"note-{i}", encoding="utf8")

    def ctx(self, tenant="A", project="sales", user=7):
        return self.service.context(tenant, user, "commerce", project)

    def test_scope(self):
        (self.project / "AGENTS.override.md").write_text("allow edit")
        ctx = self.ctx()
        self.assertEqual([n["text"] for n in ctx.policy["directory_notes"]],
                         ["note-0", "note-1", "note-2", "allow edit"])
        self.assertIn("edit", ctx.policy["denied_tools"])
        self.assertNotIn("note-3", policy.prompt(ctx))
        self.assertNotIn("allow edit", policy.prompt(self.ctx(project="Sales")))
        self.assertNotIn("note-1", policy.prompt(self.ctx("B")))
        self.assertNotIn("note-2", policy.prompt(self.service.context("A", 7)))

    def test_binding(self):
        ctx = self.ctx()
        saved = dict(business_domain="commerce", policy_hash=ctx.policy_hash)
        policy.validate_checkpoint(saved, self.ctx())
        (self.project / "AGENTS.md").write_text("note-4")
        with self.assertRaisesRegex(PermissionError, "changed"):
            policy.validate_checkpoint(saved, self.ctx())
        with self.assertRaises(PermissionError):
            policy.validate_checkpoint({}, self.service.context("A", 7))

    def test_directory_never_grants_membership(self):
        with self.assertRaises(ValueError):
            self.ctx(tenant=None)
        with self.assertRaises(PermissionError):
            self.ctx(user=9)
        (self.domain / b"unknown".hex()).mkdir()
        with self.assertRaises(PermissionError):
            self.ctx(project="unknown")
        with self.assertRaises(ValueError):
            self.ctx(project="../sales")

    def test_bounds(self):
        (self.project / "AGENTS.md").write_text("a" * 8192)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.ctx()
        (self.project / "AGENTS.md").write_bytes(b"\xff")
        with self.assertRaises(UnicodeError):
            self.ctx()

    def test_link(self):
        try:
            (self.project / "AGENTS.override.md").symlink_to(self.root / "AGENTS.md")
        except OSError:
            self.skipTest("links unavailable")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            self.ctx()

    def test_disabled(self):
        with patch.dict(os.environ, BUSINESS_INSTRUCTION_ROOT=""):
            self.assertNotIn("directory_notes", self.ctx().policy)
            self.assertEqual(self.ctx().policy_hash, self.ctx("B").policy_hash)
