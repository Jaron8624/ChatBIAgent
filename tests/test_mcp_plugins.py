import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from core.context_store import context_identity
from tools.mcp_protocol import MCPToolServer, ToolDefinition, create_mcp_pool_from_env


class MCPPluginTests(unittest.IsolatedAsyncioTestCase):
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

    def test_only_enabled_manifest_entries_can_connect(self):
        entries = [{"id": "metrics", "title": "Metrics", "enabled": True,
                    "tenants": ["finance"], "tools": ["lookup"]},
                   {"id": "disabled", "title": "Disabled", "enabled": False,
                    "tenants": ["finance"], "tools": ["lookup"]}]
        with patch.dict("os.environ", {"MCP_PLUGIN_MANIFEST": json.dumps(entries),
                       "MCP_SERVERS": "metrics:https://example.invalid/mcp;disabled:dummy;undeclared:dummy"}):
            self.assertEqual(create_mcp_pool_from_env().server_count, 1)
