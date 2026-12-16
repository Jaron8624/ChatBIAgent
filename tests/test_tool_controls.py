import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from infra.postgresql_client import PostgreSQLParentClient
from tools.mcp_protocol import MCPToolServer, ToolDefinition


class ToolControls(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.server = MCPToolServer()
        self.name = "files:write_file"
        self.handler = AsyncMock(return_value="done")
        self.tool = ToolDefinition(self.name, "write", {}, handler=self.handler)
        self.server.register_tool(self.tool)
        self.owner = ("tenant", 7)

    async def ticket(self):
        response = await self.server.call_tool(self.name, {"file": "a"}, reviewer=self.owner)
        return response["error"]["ticket"]

    async def test_discovery_and_single_use(self):
        self.assertFalse(self.server.list_tools()["result"]["tools"])
        self.assertTrue(self.server.list_tools(show_restricted=True)["result"]["tools"][0]["requires_approval"])
        self.assertIn("error", await self.server.call_tool(self.name, {"file": "a"}))
        ticket = await self.ticket()
        replies = await asyncio.gather(*(self.server.call_tool(
            self.name, {"file": "a"}, reviewer=self.owner, approval_token=ticket
        ) for _ in range(2)))
        self.assertEqual(sum("result" in r for r in replies), 1)
        self.handler.assert_awaited_once_with(file="a")

    async def test_reject_changed_call(self):
        for owner, file in [(("other", 7), "a"), (("tenant", 8), "a"), (self.owner, "b")]:
            reply = await self.server.call_tool(self.name, {"file": file}, reviewer=owner,
                                                approval_token=await self.ticket())
            self.assertIn("error", reply)
        ticket = await self.ticket()
        self.server.register_tool(self.tool)
        reply = await self.server.call_tool(self.name, {"file": "a"}, reviewer=self.owner, approval_token=ticket)
        self.assertIn("error", reply)
        self.handler.assert_not_awaited()

    async def test_deny_precedes_approval(self):
        with patch.dict(os.environ, MCP_DENIED_TOOLS="files:*"):
            server = MCPToolServer()
        server.register_tool(self.tool)
        self.assertFalse(server.list_tools(show_restricted=True)["result"]["tools"])
        reply = await server.call_tool(self.name, {}, reviewer=self.owner)
        self.assertEqual(reply["error"]["code"], -32601)
        self.handler.assert_not_awaited()

    async def test_timeout_and_cancellation(self):
        with patch.dict(os.environ, MCP_CALL_TIMEOUT="0.02"):
            server = MCPToolServer()
        for side_effect, expected in [("read_only", "timeout"), ("unknown", "uncertain")]:
            wait = AsyncMock(side_effect=asyncio.Event().wait)
            server.register_tool(ToolDefinition("wait", "", {}, handler=wait, side_effect=side_effect))
            reply = await server.call_tool("wait", {})
            self.assertEqual(reply["error"]["message"], "tool_" + expected)
            wait.assert_awaited_once()
        task = asyncio.create_task(server.call_tool("wait", {}))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(server.get_call_log()[-1]["status"], "cancelled")

    async def test_failure_flags_and_private_log(self):
        for value in ['{"ok":false}', {"isError": True}, {"success": False}]:
            self.server.register_tool(ToolDefinition("query", "", {}, handler=AsyncMock(return_value=value)))
            reply = await self.server.call_tool("query", {"q": "private"})
            self.assertTrue(reply["result"]["isError"])
        self.assertNotIn("private", str(self.server.get_call_log()))
        for _ in range(258):
            await self.server.call_tool("private", {})
        self.assertEqual(len(self.server.get_call_log()), 256)
        self.assertNotIn("private", str(self.server.get_call_log()))

    async def test_database_bootstrap_retry_is_selective(self):
        import asyncpg
        db = object.__new__(PostgreSQLParentClient)
        db.auto_create_db, db.dsn, db.min_size, db.max_size = False, "dummy", 1, 2
        with patch("asyncpg.create_pool", new_callable=AsyncMock) as connect, patch("asyncio.sleep", new_callable=AsyncMock):
            connect.side_effect = [asyncpg.CannotConnectNowError(), ConnectionRefusedError(), "connected"]
            self.assertEqual(await db._connect_pool(), "connected")
            self.assertEqual(connect.await_count, 3)
            connect.side_effect = asyncpg.InvalidPasswordError()
            with self.assertRaises(asyncpg.InvalidPasswordError):
                await db._connect_pool()
            self.assertEqual(connect.await_count, 4)

    async def test_parallel_reads_failure_and_barrier(self):
        from tools.mcp_protocol import MCPToolRouter
        from types import SimpleNamespace
        entered = asyncio.Event()
        order = []

        async def first():
            await asyncio.wait_for(entered.wait(), 1)
            order.append("first")
            return "ok"

        async def second():
            order.append("second")
            entered.set()
            return {"ok": False}

        async def write():
            order.append("write")
            return "saved"

        tools = [ToolDefinition(name, "", {}, handler=handler, side_effect=side, parallel_safe=True)
                 for name, handler, side in [("first", first, "read_only"), ("second", second, "read_only"),
                                             ("write", write, "unknown")]]
        for tool in tools:
            self.server.register_tool(tool)
        with patch("tools.mcp_protocol.LLMReranker", return_value=SimpleNamespace(
                rerank=AsyncMock(return_value=tools + [tools[-1]]))), patch(
                "core.query_rewriter.QueryRewriter", return_value=SimpleNamespace(rewrite=AsyncMock(return_value="x"))):
            router = MCPToolRouter(self.server)
            self.assertEqual(await router.route_and_execute("x", top_k=4), ["first: ok", "write: saved"])
        self.assertEqual(order, ["second", "first", "write"])
        self.assertEqual([e["status"] for e in router.last_tool_events], ["success", "error", "success"])

    def test_parallel_allowlist(self):
        from tools.mcp_plugins import MCPPlugin
        plugin = dict(id="files", title="files", tenants=["t"], tools=["read"])
        with self.assertRaises(ValueError):
            MCPPlugin(**plugin, parallel_reads=["write"])
        self.assertEqual(MCPPlugin(**plugin, parallel_reads=["read"]).parallel_reads, ("read",))

    async def test_approval_cannot_survive_policy_removal(self):
        self.server.register_tool(ToolDefinition("lookup", "", {}, handler=self.handler))
        reply = await self.server.call_tool("lookup", {}, reviewer=self.owner, approval_token="stale")
        self.assertEqual(reply["error"]["code"], -32013)
        self.handler.assert_not_awaited()

    async def test_tool_replaced_during_shared_check(self):
        async def replace(*args):
            self.server.register_tool(self.tool)
            return True, None
        with patch.object(self.server._approvals, "check", replace):
            reply = await self.server.call_tool(self.name, {}, reviewer=self.owner, approval_token="token")
        self.assertEqual(reply["error"]["code"], -32010)
        self.handler.assert_not_awaited()

    async def test_unavailable_store_never_falls_back(self):
        with patch.dict(os.environ, MCP_APPROVAL_RELEASE="release-test"):
            server = MCPToolServer()
        server.register_tool(self.tool)
        with patch("infra.postgresql_client.get_postgresql_client", side_effect=ConnectionError()):
            reply = await server.call_tool(self.name, {}, reviewer=self.owner)
        self.assertIn("error", reply)
        self.assertFalse(server._approvals.pending)
        self.handler.assert_not_awaited()

    async def test_hook_failure_is_asymmetric(self):
        def broken(event):
            raise ValueError("failure")
        server = self.server
        server.register_tool(ToolDefinition("lookup", "", {}, handler=self.handler))
        server.add_hook("after", broken)
        self.assertIn("result", await server.call_tool("lookup", {}))
        server.add_hook("before", broken)
        self.assertIn("error", await server.call_tool("lookup", {}))
        self.handler.assert_awaited_once()

    async def test_pre_hook_cannot_replace_approval(self):
        seen = []
        self.server.add_hook("before", lambda event: True)
        self.server.add_hook("after", seen.append)
        await self.server.call_tool(self.name, {"secret": "private"})
        await self.ticket()
        self.assertEqual([e.status for e in seen], ["denied", "awaiting_approval"])
        self.assertNotIn("private", str(seen))
        self.handler.assert_not_awaited()

    async def test_parallel_project_policies(self):
        from governance import policy
        from governance.context import BusinessContext, business_context
        config = {"global": {"denied_tools": ["global"]}, "domains": {"sales": {
            "projects": {"a": {"denied_tools": ["lookup"], "planning_rules": ["only-a"]},
                         "b": {"planning_rules": ["only-b"]}}}}}
        self.server.register_tool(ToolDefinition("lookup", "", {}, handler=self.handler))
        async def run(project):
            rules, digest = policy.resolve("sales", project)
            ctx = BusinessContext(domain="sales", project=project, policy=rules, policy_hash=digest)
            with business_context(ctx):
                await asyncio.sleep(0)
                visible = [t["name"] for t in self.server.list_tools()["result"]["tools"]]
                self.assertIn("global", rules["denied_tools"])
                self.assertEqual("lookup" in visible, project == "b")
                return policy.prompt(ctx), await self.server.call_tool("lookup", {})
        with patch.object(policy, "_configuration", return_value=config):
            a, b = await asyncio.gather(run("a"), run("b"))
            self.assertNotIn("only-b", a[0])
            self.assertNotIn("only-a", b[0])
            self.assertIn("only-b", b[0])
            self.assertIn("error", a[1])
            self.assertIn("result", b[1])
            self.assertNotIn("projects", policy.resolve("sales")[0])
            with self.assertRaises(PermissionError):
                policy.resolve("sales", "missing")
        self.handler.assert_awaited_once()

    def test_project_checkpoint_scope_and_sibling_changes(self):
        from governance import policy
        from governance.context import BusinessContext
        config = {"global": {}, "domains": {"default": {"projects": {"x": {}, "y": {}}}}}
        with patch.object(policy, "_configuration", return_value=config):
            _, initial = policy.resolve("default", "x")
            _, other = policy.resolve("default", "y")
            config["domains"]["default"]["projects"]["y"]["planning_rules"] = ["changed"]
            self.assertEqual(policy.resolve("default", "x")[1], initial)
            ctx = BusinessContext(project="x", policy_hash=initial)
            for checkpoint in ({}, {"business_domain": "default", "policy_hash": other}):
                with self.assertRaises(PermissionError):
                    policy.validate_checkpoint(checkpoint, ctx)
            policy.validate_checkpoint({"business_domain": "default", "policy_hash": initial}, ctx)
