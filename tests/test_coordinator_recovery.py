import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from core.collaboration import run_parallel_subtasks


class CoordinatorRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_the_interrupted_read_is_rerun(self):
        store = {}
        first_saved = asyncio.Event()
        block_second = asyncio.Event()
        calls = []

        async def save(key, value):
            store[key] = value
            if key.endswith(":0"):
                first_saved.set()
            return True

        async def read(query):
            calls.append(query)
            if query == "second":
                await block_second.wait()
            return {"result": query, "tool_events": [{"tool_name": query}]}

        checkpoints = SimpleNamespace(load_session_snapshot=AsyncMock(side_effect=store.get),
                                      save_session_snapshot=save)
        plan = [{"worker": "data_worker", "query": q} for q in ("first", "second")]
        options = {"checkpoints": checkpoints, "thread_id": "run:coordinator"}
        task = asyncio.create_task(run_parallel_subtasks(plan, {"data_worker": read}, **options))
        await asyncio.wait_for(first_saved.wait(), timeout=1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        block_second.set()
        result = await run_parallel_subtasks(plan, {"data_worker": read}, **options)
        self.assertEqual(calls.count("first"), 1)
        self.assertEqual(calls.count("second"), 2)
        self.assertEqual([row["tool_events"][0]["tool_name"] for row in result], ["first", "second"])

    async def test_checkpoint_from_another_plan_is_rejected(self):
        checkpoints = SimpleNamespace(load_session_snapshot=AsyncMock(
            return_value={"worker": "schema_worker", "query": "different", "result": "sensitive"}))
        executor = AsyncMock()
        with self.assertRaisesRegex(ValueError, "checkpoint_mismatch"):
            await run_parallel_subtasks([{"worker": "schema_worker", "query": "schema"}],
                                        {"schema_worker": executor},
                                        checkpoints=checkpoints, thread_id="run:coordinator")
        executor.assert_not_awaited()
