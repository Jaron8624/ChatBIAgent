"""Cold registry and duplicate seed regression tests for local concurrency."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
from threading import Barrier
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from sqlalchemy import func, select
from governance.schema import records
from harness.models import EvalCase
from harness.store import HarnessStore, audit_events, datasets, dataset_versions, dataset_cases


class ConcurrentHarnessBootstrapTests(unittest.TestCase):
    def test_fresh_registry_and_identical_seeds_are_idempotent(self):
        workers = 8
        with tempfile.TemporaryDirectory() as tmp:
            url = f"sqlite:///{(Path(tmp) / 'registry.db').as_posix()}"
            ready = Barrier(workers, timeout=15)
            seed_ready = Barrier(workers, timeout=15)
            cases = [
                EvalCase(case_id="one", input={"query": "one"}, expected={"value": 1}),
                EvalCase(case_id="two", input={"query": "two"}, expected={"value": 2}),
            ]

            def worker(_):
                ready.wait()
                store = HarnessStore(url)
                try:
                    seed_ready.wait()
                    version = store.register_dataset("concurrent-seed", cases)
                    self.assertEqual(len(store.get_dataset_cases(version)), 2)
                    return version
                finally:
                    store.engine.dispose()

            with ThreadPoolExecutor(max_workers=workers) as pool:
                versions = list(pool.map(worker, range(workers)))

            self.assertEqual(len(set(versions)), 1)
            store = HarnessStore(url)
            try:
                with store.engine.connect() as conn:
                    self.assertEqual(conn.execute(
                        select(func.count()).select_from(records)
                        .where(records.c.id == "migration_rule_usage_v1")
                    ).scalar_one(), 1)
                    for table, count in ((datasets, 1), (dataset_versions, 1), (dataset_cases, 2)):
                        self.assertEqual(conn.execute(
                            select(func.count()).select_from(table)
                        ).scalar_one(), count)
                    self.assertEqual(conn.execute(
                        select(func.count()).select_from(audit_events)
                        .where(audit_events.c.entity_id == versions[0])
                        .where(audit_events.c.action == "created")
                    ).scalar_one(), 1)
            finally:
                store.engine.dispose()


if __name__ == "__main__":
    unittest.main()
