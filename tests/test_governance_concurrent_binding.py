"""Concurrent session binding preserves immutable domain and versioned CAS."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from harness.store import HarnessStore
from governance.service import GovernanceService, GovernanceConflict


class ConcurrentSessionBindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = HarnessStore(f"sqlite:///{(Path(self.tmp.name) / 'binding.db').as_posix()}")
        self.service = GovernanceService(self.store)

    def tearDown(self):
        self.store.engine.dispose()
        self.tmp.cleanup()

    def test_same_binding_from_many_threads_has_one_version(self):
        n = 12
        barrier = Barrier(n, timeout=15)

        def bind(_):
            barrier.wait()
            return self.service.context("lab", 27, "default", session_id="new-session")

        with ThreadPoolExecutor(max_workers=n) as pool:
            contexts = list(pool.map(bind, range(n)))
        self.assertTrue(all(ctx.domain == "default" for ctx in contexts))
        rid = self.service.key("lab", "*", "session", [27, "new-session"])
        row = self.service.get(rid, "lab", "*")
        self.assertEqual(row["version"], 1)
        self.assertEqual(row["payload"], {"domain": "default", "project": "", "user_id": 27})

    def test_concurrent_conflicting_domains_never_overwrite_binding(self):
        self.service.create_domain("lab", "commerce", 27, {})
        barrier = Barrier(2, timeout=15)

        def bind(domain):
            barrier.wait()
            try:
                return self.service.context("lab", 27, domain, session_id="contended").domain
            except PermissionError:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(bind, ["default", "commerce"]))
        winners = [x for x in result if x is not None]
        self.assertEqual(len(winners), 1)
        rid = self.service.key("lab", "*", "session", [27, "contended"])
        row = self.service.get(rid, "lab", "*")
        self.assertEqual(row["version"], 1)
        self.assertEqual(row["payload"]["domain"], winners[0])
        loser = next(x for x in ("default", "commerce") if x != winners[0])
        with self.assertRaises(PermissionError):
            self.service.context("lab", 27, loser, session_id="contended")

    def test_generic_put_retains_compare_and_swap(self):
        key = self.service.key("lab", "default", "test", "x")
        self.service.put(key, "lab", "default", "test", {"v": 1})
        with self.assertRaises(GovernanceConflict):
            self.service.put(key, "lab", "default", "test", {"v": 2}, expected=0)
        updated = self.service.put(key, "lab", "default", "test", {"v": 3}, expected=1)
        self.assertEqual(updated["version"], 2)
        self.assertEqual(updated["payload"], {"v": 3})


if __name__ == "__main__":
    unittest.main()
