"""Run with python scripts/mcp_parallel_probe.py. Uses real stdio and fixed model decisions."""
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch


def serve():
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("fixture")
    running = 0

    async def sample(delay):
        nonlocal running
        running += 1
        start = time.perf_counter()
        try:
            await asyncio.sleep(delay)
            return f"{start},{time.perf_counter()}"
        finally:
            running -= 1

    @app.tool()
    async def one() -> str:
        return await sample(.25)

    @app.tool()
    async def two() -> str:
        return await sample(.20)

    @app.tool()
    async def barrier() -> str:
        return str(running)

    app.run()


async def bench(enabled):
    from tools.mcp_protocol import MCPServerPool, MCPToolRouter
    from tools.mcp_plugins import MCPPlugin, plugin_console_scope

    names = ["one", "two", "barrier"]
    plugin = MCPPlugin(id="demo", enabled=True, title="demo", tenants=["lab"],
                       tools=names, parallel_reads=names[:2] if enabled else [])
    pool = MCPServerPool({"demo": plugin})
    pool.register_external("demo", command=sys.executable, args=[str(Path(__file__).resolve()), "--serve"])
    try:
        await pool.connect_all()
        server = pool.get_local_server()
        with plugin_console_scope(1, "different"):
            assert not server.list_tools()["result"]["tools"]
        choice = [SimpleNamespace(name="demo:" + name) for name in names]
        with (
            plugin_console_scope(1, "lab"),
            patch("tools.mcp_protocol.LLMReranker", return_value=SimpleNamespace(
                rerank=AsyncMock(return_value=choice))),
            patch("core.query_rewriter.QueryRewriter", return_value=SimpleNamespace(
                rewrite=AsyncMock(return_value="q"))),
        ):
            router = MCPToolRouter(server)
            samples = []
            for _ in range(5):
                start = time.perf_counter()
                out = await router.route_and_execute("q", top_k=3)
                samples.append(round((time.perf_counter() - start) * 1000, 1))
                assert len(out) == 3 and out[0].startswith("demo:one:") and out[-1] == "demo:barrier: 0", out
                a, b = [list(map(float, x.split(": ")[1].split(","))) for x in out[:2]]
                assert (max(a[0], b[0]) < min(a[1], b[1])) == enabled
            return {"samples_ms": samples, "median_ms": statistics.median(samples)}
    finally:
        await pool.disconnect_all()


async def main():
    print(json.dumps({"serial": await bench(False), "parallel": await bench(True)}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--serve"]:
        serve()
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
        asyncio.run(main())
