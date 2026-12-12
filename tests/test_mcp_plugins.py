import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from core.context_store import context_identity
from tools.mcp_protocol import MCPToolClient, MCPToolServer, ToolDefinition, create_mcp_pool_from_env


class MCPPluginTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_replaced_after_discovery_cannot_run_with_stale_revision(self):
        server = MCPToolServer()
        client = MCPToolClient()
        client.connect_local(server)
        original = AsyncMock(return_value="original")
        replacement = AsyncMock(return_value="replacement")
        server.register_tool(ToolDefinition("lookup", "Lookup", {"type": "object"}, handler=original))
        old = (await client.list_tools())[0]["registry_revision"]
        server.register_tool(ToolDefinition("lookup", "Lookup", {"type": "object"}, handler=replacement))
        with self.assertRaisesRegex(Exception, "tool_registration_changed"):
            await client.call_tool("lookup", {}, expected_revision=old)
        original.assert_not_called()
        replacement.assert_not_called()
        new = (await client.list_tools())[0]["registry_revision"]
        self.assertEqual(await client.call_tool("lookup", {}, expected_revision=new), "replacement")
        replacement.assert_awaited_once()

    async def test_discovery_and_direct_calls_require_allowed_tenant(self):
        server = MCPToolServer()
        handler = AsyncMock(return_value="ok")
        server.register_tool(ToolDefinition("facts:lookup", "Lookup", {"type": "object"},
                                            handler=handler, plugin_tenants=("finance",)))
        self.assertEqual(server.list_tools()["result"]["tools"], [])
        with context_identity(4, "other", "session"):
            self.assertIn("error", await server.call_tool("facts:lookup", {}))
        handler.assert_not_called()
        with context_identity(4, "finance", "session"):
            self.assertEqual(server.list_tools()["result"]["tools"][0]["name"], "facts:lookup")
            self.assertNotIn("error", await server.call_tool("facts:lookup", {}))
        handler.assert_awaited_once()

    async def test_background_discovery_and_invocation_allow_only_read_only_tools(self):
        from infra.session_inbox import background_dispatch

        server = MCPToolServer()
        read = AsyncMock(return_value="verified")
        write = AsyncMock(return_value="written")
        for name, effect, handler in (("lookup", "read_only", read), ("change", "unknown", write)):
            server.register_tool(ToolDefinition(name, name, {"type": "object"},
                                                handler=handler, side_effect=effect))
        token = background_dispatch.set(True)
        try:
            listed = server.list_tools()["result"]["tools"]
            self.assertEqual([item["name"] for item in listed], ["lookup"])
            self.assertIn("error", await server.call_tool("change", {}))
            self.assertNotIn("error", await server.call_tool("lookup", {}))
        finally:
            background_dispatch.reset(token)
        write.assert_not_called()
        read.assert_awaited_once()

    def test_only_enabled_manifest_entries_can_connect(self):
        entries = [{"id": "metrics", "title": "Metrics", "enabled": True,
                    "tenants": ["finance"], "tools": ["lookup"]},
                   {"id": "disabled", "title": "Disabled", "enabled": False,
                    "tenants": ["finance"], "tools": ["lookup"]}]
        with patch.dict("os.environ", {"MCP_PLUGIN_MANIFEST": json.dumps(entries),
                       "MCP_SERVERS": "metrics:https://example.invalid/mcp;disabled:dummy;undeclared:dummy"}):
            self.assertEqual(create_mcp_pool_from_env().server_count, 1)
