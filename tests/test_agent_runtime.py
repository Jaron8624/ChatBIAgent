import asyncio
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from infra.agent_runtime import LimitExceeded, active, project, read_sql, tool_execution, turn
from infra.model_route import Route, choose
from harness.trajectory import trajectory


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_children(self):
        async def run(role, tool):
            with turn(role) as child:
                await asyncio.sleep(0)
                with tool_execution(tool, "read_only"):
                    self.assertIs(active.get(), child)
                with self.assertRaises(PermissionError):
                    child.admit("delete")
                return child.calls
        with turn() as parent:
            self.assertEqual(await asyncio.gather(run("schema_worker", "get_table_schema"),
                                                  run("memory_worker", "get_memory")), [1, 1])
            self.assertEqual(parent.calls, 2)
        self.assertIsNone(active.get())

    async def test_reserved_tokens(self):
        model = NS(model_name="budget", ainvoke=AsyncMock())
        with patch.dict(os.environ, TURN_TOKEN_LIMIT="3200"), turn():
            await Route(model).ainvoke(["hi"])
            with self.assertRaises(LimitExceeded):
                await Route(model).ainvoke(["hi"])
            self.assertEqual(model.ainvoke.await_count, 1)

    async def test_circuit_and_no_partial_stream_retry(self):
        first = NS(model_name="bad", ainvoke=AsyncMock(side_effect=TimeoutError))
        second = NS(model_name="ok", ainvoke=AsyncMock(return_value=1))
        for _ in range(4):
            self.assertEqual(await Route(first, second).ainvoke([]), 1)
        self.assertEqual(first.ainvoke.await_count, 3)

        async def broken(messages):
            yield "one"
            raise TimeoutError
        with self.assertRaises(TimeoutError):
            async for value in Route(NS(model_name="stream", astream=broken), second).astream([]):
                self.assertEqual(value, "one")
        self.assertEqual(second.ainvoke.await_count, 4)

    async def test_auto_protocol(self):
        t = NS(name="test", input_schema={}, description="test")
        m = NS(bind_tools=lambda schema: NS(ainvoke=AsyncMock(return_value=NS(
            tool_calls=[dict(name="test", args={})]))))
        with patch.dict(os.environ, AGENT_TOOL_MODE="auto"):
            self.assertEqual((await choose(m, [t], [], str))["tool"], "test")
            m.bind_tools = lambda schemas: NS(ainvoke=AsyncMock(side_effect=NotImplementedError))
            m.ainvoke = AsyncMock(return_value=NS(content="fallback"))
            self.assertEqual(await choose(m, [t], [], str), "fallback")

    def test_cache(self):
        calls = []
        def fetch(sql):
            calls.append(sql)
            return '{"rows":[]}'
        for i in range(2):
            with patch.dict(os.environ, TURN_SQL_CACHE="1"), turn() as root:
                for _ in range(2):
                    read_sql("select 1", [], fetch)
                self.assertEqual(root.hits, 1)
                with tool_execution("edit", "write"):
                    pass
                read_sql("select 1", [], fetch)
                for _ in range(2):
                    read_sql("select random()", [], fetch)
        self.assertEqual(len(calls), 8)

    def test_items(self):
        rows = [dict(id=i, turn_id="run", event=dict(type=t)) for i, t in enumerate(
            ["user", "session", "node_start", "node_complete", "finished"])]
        items = project("s", rows)
        self.assertTrue(trajectory(items)["passed"])
        self.assertFalse(trajectory(items, require_sql=True)["passed"])
        self.assertFalse(trajectory(items + items[-1:])["passed"])
        self.assertFalse(trajectory(items[:-1])["passed"])

    async def test_warm(self):
        from memory.warm_summary import schedule, take
        key = (1, asyncio.get_running_loop())
        old = [{"role": "user", "content": "abc"}]
        for changed in (True, False):
            schedule(key, [], old, AsyncMock(return_value="digest"))
            await asyncio.sleep(0)
            summary, rest = take(key, [], ([dict(old[0], content="d")] if changed else old)+old)
            self.assertEqual(summary, "" if changed else "digest")
            if not changed:
                self.assertEqual(rest, old)

    async def test_rca_fallback(self):
        from chatbi.root_cause import RootCauseAnalyzer
        analyzer = RootCauseAnalyzer.__new__(RootCauseAnalyzer)
        questions = [dict(sql="select 1", related_hypotheses=["x"]),
                     dict(sql="select 2", related_hypotheses=["x"], fallback_only=True)]
        analyzer.planner = NS(plan=AsyncMock(return_value=dict(evidence_queries=questions)))
        analyzer.synthesizer = NS(synthesize=AsyncMock(return_value="report"))
        for ok in (True, False):
            analyzer.gatherer = NS(gather=AsyncMock(side_effect=[
                [dict(ok=ok, row_count=1, related_hypotheses=["x"])], []]))
            await analyzer.analyze("why")
            self.assertEqual(analyzer.gatherer.gather.await_count, 1 if ok else 2)

