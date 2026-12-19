import os
import sys
import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from core.collaboration import clean_plan, run_parallel_subtasks
from core.react_agent import ToolEvidencePersistenceError, ToolExecutionUncertain

DATA = dict(worker="data_worker", query="orders")


class ChildBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_untrusted_plan_is_bounded(self):
        for plan in ([], [DATA]*5, [None], [dict(DATA, query=" ")],
                     [dict(DATA, worker="shell")], [dict(DATA, query=42)]):
            with self.assertRaises(ValueError):
                clean_plan(plan)

    async def test_planner_cannot_provide_evidence(self):
        plan = [dict(DATA, status="restored", tool_events=["fake"], result="fake")]
        result, = await run_parallel_subtasks(plan, {"data_worker": AsyncMock(return_value="ok")})
        self.assertEqual(result, dict(DATA, status="success", result="ok"))

    async def test_no_failed_tool_evidence(self):
        bad = dict(result="incomplete", status="failed", tool_events=["fake"])
        result, = await run_parallel_subtasks([DATA], {"data_worker": AsyncMock(return_value=bad)})
        self.assertEqual(result, dict(DATA, status="failed", result=""))

    async def test_invalid_schema_is_never_saved(self):
        for value in ('{"error":"denied"}', 'not-json', '{}', '{"x": {}}'):
            store = SimpleNamespace(load_session_snapshot=AsyncMock(return_value=None),
                                    save_session_snapshot=AsyncMock())
            row, = await run_parallel_subtasks(
                [dict(DATA, worker="schema_worker")], {"schema_worker": AsyncMock(return_value=value)},
                checkpoints=store, thread_id="thread")
            self.assertEqual(row["status"], "failed")
            store.save_session_snapshot.assert_not_awaited()

    async def test_fail_closed_on_uncertain_result(self):
        for exc in (ToolExecutionUncertain, ToolEvidencePersistenceError):
            with self.assertRaises(exc):
                await run_parallel_subtasks([DATA], {"data_worker": AsyncMock(side_effect=exc())})

    async def test_identical_queries_keep_separate_slots(self):
        store = SimpleNamespace(load_session_snapshot=AsyncMock(return_value=None),
                                save_session_snapshot=AsyncMock(return_value=True))

        async def run(query, slot):
            return slot

        rows = await run_parallel_subtasks([DATA, DATA], {"data_worker": AsyncMock()},
                                            checkpoints=store, thread_id="run", resumable_data_worker=run)
        self.assertEqual([r["result"] for r in rows], ["run:child:0:tools", "run:child:1:tools"])

    async def test_timeout_keeps_other_worker(self):
        async def run(query):
            if query == "slow":
                await asyncio.Event().wait()
            return "ok"
        with patch.dict(os.environ, COORDINATOR_CHILD_TIMEOUT_SECONDS="0.05"):
            rows = await run_parallel_subtasks([dict(DATA, query="slow"), DATA], {"data_worker": run})
        self.assertEqual([r["status"] for r in rows], ["timeout", "success"])
        self.assertEqual(rows[0]["result"], "")

    async def test_invalid_timeout(self):
        for value in ("nan", "0", "inf", "-1"):
            with patch.dict(os.environ, COORDINATOR_CHILD_TIMEOUT_SECONDS=value):
                with self.assertRaises(ValueError):
                    await run_parallel_subtasks([DATA], {})

    async def test_progress_is_scoped_and_redacted(self):
        progress = []

        async def on_child(index, worker, status, ms):
            progress.append((index, worker, status))

        second = asyncio.Event()

        async def work(query):
            if query == "private":
                await second.wait()
            else:
                second.set()
            return "private-result"

        await run_parallel_subtasks([dict(DATA, query="private"), DATA],
                                    {"data_worker": work}, on_child=on_child)
        self.assertEqual([(i, s) for i, w, s in progress],
                         [(0, "start"), (1, "start"), (1, "success"), (0, "success")])
        self.assertNotIn("private", str(progress))

    async def test_progress_cancellation(self):
        events = []

        async def event(index, worker, status, ms):
            events.append(status)

        with self.assertRaises(asyncio.CancelledError):
            await run_parallel_subtasks([DATA], {"data_worker": AsyncMock(side_effect=asyncio.CancelledError())},
                                        on_child=event)
        self.assertEqual(events, ["start", "cancelled"])
