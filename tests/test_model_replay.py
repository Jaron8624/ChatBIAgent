import asyncio
import json
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from core.react_agent import ReActAgent
from harness.model_replay import ModelFrame, RecordingModel, ReplayMismatch, ReplayModel
from harness.models import content_hash
from tools.mcp_protocol import MCPToolClient, MCPToolServer, ToolDefinition


class ModelReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_reads_settle_in_declared_order_through_real_mcp(self):
        released = asyncio.Event()
        finished = []
        snapshots = []

        async def handler(query):
            if query == "first":
                await asyncio.wait_for(released.wait(), timeout=1)
            else:
                released.set()
            finished.append(query)
            return query

        async def save(progress):
            snapshots.append(progress)

        tool = ToolDefinition("lookup", "Lookup", {"type": "object"}, handler=handler,
                              side_effect="read_only", parallel_safe=True)
        server = MCPToolServer()
        server.register_tool(tool)
        client = MCPToolClient()
        client.connect_local(server)
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
            SimpleNamespace(content=json.dumps({"action": "parallel_tools", "calls": [
                {"tool": "lookup", "args": {"query": query}} for query in ("first", "second")
            ]})),
            SimpleNamespace(content=json.dumps({"action": "final", "answer": "both"})),
        ]))
        result = await ReActAgent(model=model).run("check", [tool], client.call_tool, save_progress=save)
        self.assertEqual(finished, ["second", "first"])
        self.assertEqual([event["result"] for event in result["tool_calls"]], ["first", "second"])
        self.assertEqual([event["status"] for event in snapshots[0]["tool_calls"]], ["started", "started"])
        self.assertEqual([event["status"] for event in snapshots[-1]["tool_calls"]], ["success", "success"])

    async def test_batch_with_unapproved_tool_does_not_execute_any_call(self):
        tools = [ToolDefinition("read", "Read", {}, side_effect="read_only", parallel_safe=True),
                 ToolDefinition("write", "Write", {}, side_effect="write", parallel_safe=True)]
        dispatch = AsyncMock()
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
            SimpleNamespace(content=json.dumps({"action": "parallel_tools",
                "calls": [{"tool": "read"}, {"tool": "write"}]})),
            SimpleNamespace(content=json.dumps({"action": "final", "answer": "no action"})),
        ]))
        await ReActAgent(model=model).run("check", tools, dispatch)
        dispatch.assert_not_awaited()

    async def test_replays_real_react_loop_and_mcp_tool_after_empty_result(self):
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        connection.executescript("CREATE TABLE policy(term TEXT, days INTEGER); INSERT INTO policy VALUES('签收', 7);")
        queries = []

        async def search(query):
            queries.append(query)
            row = connection.execute("SELECT days FROM policy WHERE term = ?", (query,)).fetchone()
            return "未检索到相关文档" if row is None else f"签收后{row[0]}天"

        server = MCPToolServer()
        tool = ToolDefinition("search_knowledge_base", "Fixture policy search", {
            "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
        }, handler=search, side_effect="read_only", server_context=True)
        server.register_tool(tool)
        client = MCPToolClient()
        client.connect_local(server)
        scripted = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
            SimpleNamespace(content=json.dumps({"action": "tool", "tool": tool.name, "args": {"query": "退款"}})),
            SimpleNamespace(content=json.dumps({"action": "tool", "tool": tool.name, "args": {"query": "签收"}})),
            SimpleNamespace(content=json.dumps({"action": "final", "answer": "签收后7天"})),
        ]))
        recorder = RecordingModel(scripted)
        options = {"query": "观察期是多少天", "tools": [tool], "tool_executor": client.call_tool}
        await ReActAgent(model=recorder).run(**options)
        self.assertEqual(queries, ["退款", "签收"])
        queries.clear()

        replay = ReplayModel(recorder.frames)
        result = await ReActAgent(model=replay).run(**options)
        replay.verify_complete()
        self.assertEqual(queries, ["退款", "签收"])
        self.assertEqual([item["outcome"] for item in result["tool_calls"]], ["empty", "success"])
        self.assertEqual(result["answer"], "签收后7天")
        self.assertEqual(scripted.ainvoke.await_count, 3)

        changed = ReplayModel(recorder.frames)
        await ReActAgent(model=changed).run(**{**options, "query": "退款金额是多少"})
        with self.assertRaisesRegex(ReplayMismatch, "input changed"):
            changed.verify_complete()

    async def test_replays_timeout_and_rejects_unconsumed_frames(self):
        messages = [("human", "test")]
        replay = ReplayModel([ModelFrame(content_hash(messages), timeout=True)])
        with self.assertRaisesRegex(ReplayMismatch, "not used"):
            replay.verify_complete()
        with self.assertRaises(TimeoutError):
            await replay.ainvoke(messages)
        replay.verify_complete()
