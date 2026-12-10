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
