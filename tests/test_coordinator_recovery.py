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

class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_failure_is_not_evidence_and_retry_skips_completed(self):
        from infra.lifecycle import observe
        calls, events, saved = [], [], {}

        async def save(key, value):
            saved[key] = value
            return True

        async def execute(q):
            calls.append(q)
            if q == "b" and calls.count(q) == 1:
                raise RuntimeError("private")
            return q

        plan = [{"query": q, "worker": "data_worker"} for q in "ab"]
        store = SimpleNamespace(load_session_snapshot=AsyncMock(side_effect=saved.get), save_session_snapshot=save)
        with observe(events.append):
            first, second = [await run_parallel_subtasks(plan, {"data_worker": execute},
                             checkpoints=store, thread_id="one") for _ in range(2)]
        self.assertEqual([e["status"] for e in first], ["success", "failed"])
        self.assertEqual([e["status"] for e in second], ["restored", "success"])
        self.assertEqual(calls, ["a", "b", "b"])
        self.assertNotIn("private", str((first, events)))
        self.assertEqual([e.child for e in events if e.status == "failed"], [1])

    async def test_isolation_and_cancel(self):
        from infra.lifecycle import observe, phase
        async def run(i):
            records = []
            with observe(records.append):
                with self.assertRaises(asyncio.CancelledError):
                    with phase("subtask", i):
                        await asyncio.sleep(0)
                        raise asyncio.CancelledError()
            return [(e.child, e.status) for e in records]
        result = await asyncio.gather(run(1), run(2))
        self.assertEqual(result, [[(i, "start"), (i, "cancelled")] for i in (1, 2)])

    async def test_archive_only_and_noop(self):
        from infra.lifecycle import observe
        from memory.session_recovery import SessionManager
        from unittest.mock import patch
        events = []
        manager = SessionManager()
        with observe(events.append):
            await manager.compress_if_needed("s", [])
            self.assertFalse(events)
            with patch("memory.session_recovery.SESSION_COMPRESS_THRESHOLD", 1), patch(
                    "core.context_store.get_context_store", return_value=SimpleNamespace(save=lambda **kw: "secret")):
                await manager.compress_if_needed("s", [{"role": "user", "content": "private"}] * 10)
        self.assertEqual([e.status for e in events], ["start", "archive_only"])
        self.assertNotIn("secret", str(events))

    async def test_model_events_and_counter(self):
        from infra.lifecycle import observe
        from infra.tracing import RequestTrace
        from infra.llm_usage import UsageCallback
        events, result = [], {}
        with RequestTrace().activate("test") as trace, observe(events.append):
            handler = UsageCallback()
            handler.on_llm_start({}, ["private"], run_id="secret")
            handler.on_llm_error(ValueError("private"), run_id="secret")
            trace.attach(result)
        self.assertEqual(result["lifecycle_counts"], {"model.start": 1, "model.failed": 1})
        self.assertNotIn("secret", str(events))
        self.assertEqual(events[0].operation, events[1].operation)

class SchemaChannelTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from core.context_store import context_identity
        from governance.context import BusinessContext, business_context
        from core.schema_channel import SchemaChannel
        self.enterContext(business_context(BusinessContext(user_id=9, tenant="a")))
        self.enterContext(context_identity(9, "a", "session"))
        self.channel = SchemaChannel()
        self.sample = '{"orders":{"columns":[]}}'

    async def test_scope_and_closure(self):
        from core.context_store import context_identity
        from governance.context import BusinessContext, business_context
        from core.schema_channel import read_schema
        with self.channel.receive(0, "data_worker"):
            for scope in (context_identity(9, "a", "other"), context_identity(8, "b", "session"),
                          business_context(BusinessContext(user_id=9, tenant="a", project="other"))):
                with scope, self.assertRaises(PermissionError):
                    await read_schema(self, lambda: self.sample)
            self.channel.close()
            with self.assertRaises(PermissionError):
                await read_schema(self, lambda: self.sample)

    async def test_reject_failure_and_other_registration(self):
        from core.schema_channel import read_schema
        with self.channel.receive(0, "schema_worker"):
            await read_schema(self, lambda: '{"error":"broken"}')
            self.assertIsNone(self.channel.message)
            await read_schema(self, lambda: self.sample)
        with self.channel.receive(1, "data_worker"):
            self.assertEqual(await read_schema(self, lambda: "unexpected"), self.sample)
            self.assertEqual(await read_schema(object(), lambda: "different"), "different")
        with self.channel.receive(2, "memory_worker"):
            self.assertEqual(await read_schema(self, lambda: "independent"), "independent")

    async def test_cancelled_reader_releases_lock(self):
        import threading
        from core.schema_channel import read_schema
        release = threading.Event()
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()
        def slow():
            loop.call_soon_threadsafe(entered.set)
            release.wait(2)
            return self.sample
        with self.channel.receive(0, "schema_worker"):
            task = asyncio.create_task(read_schema(self, slow))
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            release.set()
        self.assertIsNone(self.channel.message)
        with self.channel.receive(1, "data_worker"):
            self.assertEqual(await read_schema(self, lambda: self.sample), self.sample)

    async def test_policy_still_checked_for_recipient(self):
        from tools.mcp_protocol import MCPToolServer
        from tools.sql_executor import register_sql_tools
        server = MCPToolServer()
        register_sql_tools(server)
        with self.channel.receive(0, "data_worker"):
            await server.call_tool("get_table_schema", {})
        self.assertIsNotNone(self.channel.message)
        server.add_hook("before", lambda event: False)
        with self.channel.receive(1, "data_worker"):
            result = await server.call_tool("get_table_schema", {})
        self.assertEqual(result["error"]["code"], -32014)
