"""Tool/model runtime regressions: actual dispatch boundaries and fault injection."""
import asyncio
import json
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from core.react_agent import ReActAgent, ToolExecutionUncertain
from infra.agent_runtime import LimitExceeded, turn
from infra.model_route import Route, choose, CircuitOpen, _failures, _guard, _model_key
from tools.mcp_protocol import (
    MCPToolServer, MCPToolClient, MCPToolRouter, MCPServerPool, ToolDefinition,
    ToolCallRejected, ToolOutcomeUncertain,
)
from tools.mcp_plugins import MCPPlugin


SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}},
          "required": ["x"], "additionalProperties": False}


class HTTPFailure(RuntimeError):
    def __init__(self, status, text="provider failure", retry_after=None):
        super().__init__(text)
        self.status_code = status
        self.response = NS(headers={} if retry_after is None else {"Retry-After": str(retry_after)})


def native_response(*calls, content=""):
    return NS(tool_calls=list(calls), invalid_tool_calls=[], content=content)


def call(name, x, ident="id"):
    return {"name": name, "args": {"x": x}, "id": ident}


def model(name, **methods):
    return NS(model_name=name, **methods)


class ModelRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with _guard:
            _failures.clear()

    async def test_selective_non_retry_errors(self):
        for code in (400,401,403,404,422):
            error = HTTPFailure(code)
            p = model(str(code),ainvoke=AsyncMock(side_effect=error))
            s = model("spare"+str(code),ainvoke=AsyncMock(return_value="fallback"))
            with self.assertRaises(HTTPFailure):
                await Route(p,s).ainvoke(["q"])
            p.ainvoke.assert_awaited_once()
            s.ainvoke.assert_not_awaited()

    async def test_rate_limit_shared_retry_after(self):
        p = model("rate",ainvoke=AsyncMock(side_effect=HTTPFailure(429,retry_after=90)))
        s = model("spare",ainvoke=AsyncMock(return_value="fallback"))
        with patch("infra.model_route.monotonic",return_value=10):
            self.assertEqual(await Route(p,s).ainvoke([]),"fallback")
            self.assertEqual(await Route(p,s).ainvoke([]),"fallback")
            with self.assertRaises(CircuitOpen):
                await Route(p).ainvoke([])
            self.assertGreaterEqual(_failures[_model_key(p)].until,100)
        p.ainvoke.assert_awaited_once()
        self.assertEqual(s.ainvoke.await_count,2)

    async def test_half_open_single_probe_and_recovery(self):
        now = [100.0]
        entered,release=asyncio.Event(),asyncio.Event()
        count=0
        async def primary(*args,**kwargs):
            nonlocal count
            count+=1
            if count<=3:
                raise TimeoutError()
            if count==4:
                entered.set()
                await release.wait()
            return "primary"
        p=model("p",ainvoke=primary)
        s=model("s",ainvoke=AsyncMock(return_value="backup"))
        with patch("infra.model_route.monotonic",side_effect=lambda:now[0]):
            for _ in range(3):
                self.assertEqual(await Route(p,s).ainvoke([]),"backup")
            self.assertEqual(await Route(p,s).ainvoke([]),"backup")
            self.assertEqual(count,3)
            now[0]+=21
            probe=asyncio.create_task(Route(p,s).ainvoke([]))
            await asyncio.wait_for(entered.wait(),1)
            self.assertEqual(await asyncio.gather(*(Route(p,s).ainvoke([]) for _ in range(5))),
                             ["backup"]*5)
            self.assertEqual(count,4)
            release.set()
            self.assertEqual(await probe,"primary")
            self.assertEqual(await Route(p,s).ainvoke([]),"primary")
            self.assertEqual(count,5)

    async def test_stale_success_cannot_reclose_new_circuit(self):
        began,release=asyncio.Event(),asyncio.Event()
        count=0
        async def primary(*args,**kwargs):
            nonlocal count
            count+=1
            if count==1:
                began.set()
                await release.wait()
                return "old_success"
            raise TimeoutError()
        p=model("overlap",ainvoke=primary)
        s=model("spare",ainvoke=AsyncMock(return_value="backup"))
        task=asyncio.create_task(Route(p,s).ainvoke([]))
        await began.wait()
        for _ in range(3):
            self.assertEqual(await Route(p,s).ainvoke([]),"backup")
        release.set()
        self.assertEqual(await task,"old_success")
        self.assertEqual(await Route(p,s).ainvoke([]),"backup")
        self.assertEqual(count,4)

    async def test_failure_before_stream_falls_back_partial_never_does(self):
        backup_calls=[]
        async def backup(*args,**kwargs):
            backup_calls.append(1)
            yield "backup"
        async def broken(*args,**kwargs):
            if False: yield None
            raise TimeoutError()
        async def partial(*args,**kwargs):
            yield "primary prefix"
            raise TimeoutError()
        s=model("spare",astream=backup)
        self.assertEqual([c async for c in Route(model("before",astream=broken),s).astream([])],["backup"])
        seen=[]
        with self.assertRaises(TimeoutError):
            async for c in Route(model("partial",astream=partial),s).astream([]):
                seen.append(c)
        self.assertEqual(seen,["primary prefix"])
        self.assertEqual(len(backup_calls),1)

    async def test_actual_usage_failed_attempt_and_success_are_separate(self):
        p=model("p",ainvoke=AsyncMock(side_effect=TimeoutError()))
        s=model("s",ainvoke=AsyncMock(return_value=NS(usage_metadata={"input_tokens":17,"output_tokens":3,"total_tokens":20})))
        with turn() as scope:
            await Route(p,s).ainvoke(["q"])
            budget=scope.snapshot()
            self.assertEqual((budget["models"],budget["usage_records"],budget["provider_total_tokens"]), (2,2,20))
            self.assertEqual(budget["missing_usage"],1)
            self.assertFalse(budget["usage_complete"])
            self.assertEqual(budget["outcomes"],{"failed":1,"success":1})

    async def test_stream_usage_and_cancelled_half_open_are_accounted(self):
        async def stream(*args,**kwargs):
            yield NS(content="a",usage_metadata=None)
            yield NS(content="",usage_metadata={"input_tokens":6,"output_tokens":2,"total_tokens":8})
        with turn() as scope:
            result=[c async for c in Route(model("stream-usage",astream=stream)).astream([])]
            self.assertEqual(len(result),2)
            self.assertEqual(scope.snapshot()["provider_total_tokens"],8)
            self.assertTrue(scope.snapshot()["usage_complete"])
        entered=asyncio.Event()
        async def wait(*args,**kwargs):
            entered.set()
            await asyncio.Event().wait()
        p=model("probe_cancel",ainvoke=wait)
        key=_model_key(p)
        from infra.model_route import Circuit
        with patch("infra.model_route.monotonic", return_value=100):
            _failures[key]=Circuit(failures=3,until=99)
            with turn() as scope:
                task=asyncio.create_task(Route(p).ainvoke([]))
                await entered.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertFalse(_failures[key].probing)
                self.assertGreater(_failures[key].until,100)
                self.assertEqual(scope.snapshot()["outcomes"],{"cancelled":1})

    async def test_usage_persistence_failure_never_retries(self):
        p=model("p",ainvoke=AsyncMock(return_value="done"))
        s=model("s",ainvoke=AsyncMock())
        with patch("infra.agent_runtime.record_model_usage",new_callable=AsyncMock,
                   side_effect=LimitExceeded("usage ledger")):
            with self.assertRaises(LimitExceeded):
                await Route(p,s).ainvoke([])
        p.ainvoke.assert_awaited_once()
        s.ainvoke.assert_not_awaited()

    async def test_actual_overrun_passes_per_attempt_reservation(self):
        p=model("overrun",ainvoke=AsyncMock(return_value=NS(
            usage_metadata={"input_tokens":3000,"output_tokens":1000,"total_tokens":4000})))
        from infra import agent_runtime
        original=agent_runtime.record_model_usage
        with patch.dict(os.environ,TURN_TOKEN_LIMIT="10000"),turn() as scope,patch(
                "infra.agent_runtime.record_model_usage", new_callable=AsyncMock, wraps=original) as record:
            await Route(p).ainvoke(["short"])
            record.assert_awaited_once()
            args=record.await_args.kwargs
            self.assertEqual(args["reserved_tokens"],scope.snapshot()["reserved_tokens"])
            self.assertLess(args["reserved_tokens"],4000)
            self.assertEqual(args["total_tokens"],4000)
            self.assertEqual(scope.snapshot()["overrun_tokens"],4000-args["reserved_tokens"])

    async def test_real_http_client_rate_limit_fallback_and_auth_rejection(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from langchain_openai import ChatOpenAI
        requests=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                name=payload["model"]
                requests.append(name)
                if name in ("busy","forbidden"):
                    status=429 if name=="busy" else 403
                    body={"error":{"message":"rate-limited" if status==429 else "forbidden","type":"fixture"}}
                    self.send_response(status)
                    if status==429:self.send_header("Retry-After","5")
                else:
                    body={"id":"chatcmpl-fixture","object":"chat.completion","created":1,"model":name,
                          "choices":[{"index":0,"message":{"role":"assistant","content":"backup"},"finish_reason":"stop"}],
                          "usage":{"prompt_tokens":12,"completion_tokens":2,"total_tokens":14}}
                    self.send_response(200)
                body=json.dumps(body).encode()
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=Thread(target=server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join,1)
        self.addCleanup(server.shutdown)
        url=f"http://127.0.0.1:{server.server_port}/v1"
        def client(name):
            return ChatOpenAI(model=name,api_key="local-fixture",base_url=url,max_retries=0,timeout=2)
        with turn() as scope:
            route=Route(client("busy"),client("backup"))
            self.assertEqual((await route.ainvoke([("human","test")])).content,"backup")
            self.assertEqual((await route.ainvoke([("human","test")])).content,"backup")
            with self.assertRaises(Exception) as error:
                await Route(client("forbidden"),client("backup")).ainvoke([("human","test")])
            self.assertEqual(error.exception.status_code,403)
            budget=scope.snapshot()
            self.assertEqual(budget["provider_total_tokens"],28)
            self.assertEqual(budget["models"],4)
            self.assertEqual(budget["missing_usage"],2)
        self.assertEqual(requests,["busy","backup","backup","forbidden"])

    async def test_model_scope_deadline_does_not_poison_circuit(self):
        async def stalled(*args, **kwargs):
            await asyncio.sleep(2)
        p=model("deadline",ainvoke=stalled)
        s=model("spare",ainvoke=AsyncMock(return_value="backup"))
        from time import time
        with turn() as scope:
            scope.deadline_epoch=time()+.05
            with self.assertRaisesRegex(LimitExceeded,"model_scope_deadline"):
                await Route(p,s).ainvoke([])
            self.assertEqual(scope.models,1)
            self.assertEqual(scope.snapshot()["missing_usage"],1)
        self.assertEqual(_failures[_model_key(p)].failures,0)
        s.ainvoke.assert_not_awaited()

    async def test_native_alias_validation_and_explicit_capability_fallback(self):
        t=ToolDefinition("external:read","read",SCHEMA)
        def bind(schemas):
            name=schemas[0]["function"]["name"]
            self.assertRegex(name,r"^[a-zA-Z0-9_-]{1,64}$")
            return NS(ainvoke=AsyncMock(return_value=native_response(call(name,1))))
        m=model("native",bind_tools=bind)
        with patch.dict(os.environ,AGENT_TOOL_MODE="native"):
            self.assertEqual((await choose(m,[t],[],str))["tool"],t.name)
        m.bind_tools=lambda schemas:NS(ainvoke=AsyncMock(side_effect=HTTPFailure(400,"model does not support tools")))
        m.ainvoke=AsyncMock(return_value=NS(content='{"action":"tool","tool":"external:read","args":{"x":1}}'))
        agent=ReActAgent(model=m)
        with patch.dict(os.environ,AGENT_TOOL_MODE="auto"):
            self.assertEqual((await choose(m,[t],[],agent._parse_action))["args"],{"x":1})
        with patch.dict(os.environ,AGENT_TOOL_MODE="native"):
            with self.assertRaises(HTTPFailure):
                await choose(m,[t],[],agent._parse_action)
        m.bind_tools=lambda schemas:NS(ainvoke=AsyncMock(side_effect=HTTPFailure(400,"invalid tool schema unsupported type")))
        with patch.dict(os.environ,AGENT_TOOL_MODE="auto"):
            with self.assertRaises(HTTPFailure):
                await choose(m,[t],[],agent._parse_action)
        m.ainvoke.assert_awaited_once()

    async def test_mixed_native_and_duplicate_id_never_propose(self):
        tool=ToolDefinition("lookup","lookup",SCHEMA)
        for response in (native_response(call("lookup",1),content='{"action":"final","answer":"bad"}'),
                         native_response(call("lookup",1),call("lookup",2)),
                         NS(tool_calls=[],invalid_tool_calls=[{"name":"lookup"}],content="")):
            m=model("n",bind_tools=lambda schemas:NS(ainvoke=AsyncMock(return_value=response)),
                    ainvoke=AsyncMock())
            with patch.dict(os.environ,AGENT_TOOL_MODE="native"):
                with self.assertRaises(ValueError):
                    await choose(m,[tool],[],str)
            m.ainvoke.assert_not_awaited()


class ToolRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def make(self, *, side="read_only", name="lookup", parallel=True, handler=None):
        server=MCPToolServer()
        handler=handler or AsyncMock(return_value="read")
        tool=ToolDefinition(name,"lookup",SCHEMA,handler=handler,side_effect=side,parallel_safe=parallel)
        server.register_tool(tool)
        client=MCPToolClient()
        client.connect_local(server)
        return server,client,tool,handler

    async def test_authorization_schema_and_budget_before_hooks_handler(self):
        server,client,tool,handler=self.make(name="get_table_schema")
        seen=[]
        server.add_hook("before",lambda event: seen.append(event) is None)
        with turn() as root:
            with turn("memory_worker"):
                self.assertEqual(server.list_tools()["result"]["tools"],[])
                with self.assertRaises(ToolCallRejected):
                    await client.call_tool(tool.name,{"x":1})
            self.assertEqual(root.calls,0)
            for bad in ({"x":"1"},{"x":1,"hidden":True},{"x":float("nan")},{}):
                with self.assertRaises(ToolCallRejected):
                    await client.call_tool(tool.name,bad)
            self.assertEqual(seen,[])
            handler.assert_not_awaited()
            self.assertEqual(root.calls,0)
            with turn("schema_worker"):
                self.assertEqual(await client.call_tool(tool.name,{"x":4}),"read")
            self.assertEqual(root.calls,1)
            handler.assert_awaited_once_with(x=4)

    async def test_failed_write_is_uncertain_and_denial_is_definite(self):
        server,client,tool,handler=self.make(side="write",handler=AsyncMock(side_effect=ConnectionError()))
        with self.assertRaises(ToolOutcomeUncertain):
            await client.call_tool(tool.name,{"x":1})
        self.assertEqual(server.get_call_log()[-1]["status"],"uncertain")
        with self.assertRaises(ToolCallRejected):
            await client.call_tool(tool.name,{"x":"bad"})
        handler.assert_awaited_once()
        server,client,tool,handler=self.make(side="write",handler=AsyncMock(return_value={"ok":False}))
        with self.assertRaises(ToolOutcomeUncertain):
            await client.call_tool(tool.name,{"x":2})
        handler.assert_awaited_once()

    async def test_external_unknown_requires_single_use_approval(self):
        plugin=MCPPlugin(id="external",title="test",enabled=True,tenants=["t"],tools=["get","change"],parallel_reads=["get"])
        pool=MCPServerPool({"external":plugin})
        ext=NS(connect=AsyncMock(return_value=True),list_tools=AsyncMock(return_value=[
            {"name":"get","inputSchema":SCHEMA},{"name":"change","inputSchema":SCHEMA}]),
            call_tool=AsyncMock(return_value="remote"))
        pool._servers["external"]=ext
        await pool.connect_all()
        server=pool.get_local_server()
        from tools.mcp_plugins import plugin_console_scope
        with plugin_console_scope(7,"t"):
            self.assertEqual([x["name"] for x in server.list_tools()["result"]["tools"]],["external:get"])
            self.assertIn("error",await server.call_tool("external:change",{"x":1}))
            ticket=(await server.call_tool("external:change",{"x":1},reviewer=("t",7)))["error"]["ticket"]
            replies=await asyncio.gather(*(server.call_tool("external:change",{"x":1},reviewer=("t",7),
                                    approval_token=ticket) for _ in range(2)))
            self.assertEqual(sum("result" in r for r in replies),1)
        ext.call_tool.assert_awaited_once_with("change",{"x":1})

    async def test_full_batch_bad_param_duplicate_and_write_preflight(self):
        server,client,t,handler=self.make()
        w=ToolDefinition("change","write",SCHEMA,handler=AsyncMock(),side_effect="write",parallel_safe=True)
        server.register_tool(w)
        def action(calls):return {"action":"parallel_tools","calls":calls}
        a={"tool":"lookup","args":{"x":1}}
        bad={"tool":"lookup","args":{"x":"bad"}}
        for calls in ([a,bad],[a,a],[a,{"tool":"change","args":{"x":1}}]):
            m=model("json",ainvoke=AsyncMock(side_effect=[NS(content=json.dumps(action(calls))),
                                                         NS(content='{"action":"final","answer":"done"}')]))
            with patch.dict(os.environ,AGENT_TOOL_MODE="json"),turn() as scope:
                result=await ReActAgent(model=m).run("q",[t,w],client.call_tool)
                self.assertEqual(result["tool_calls"],[])
                self.assertEqual(scope.calls,0)
        handler.assert_not_awaited()
        w.handler.assert_not_awaited()

    async def test_native_json_share_validation_and_durable_results(self):
        server,client,t,handler=self.make()
        for mode in ("native","json"):
            if mode=="native":
                responses=[native_response(call("lookup",1)),native_response(content='{"action":"final","answer":"done"}')]
                m=model(mode,bind_tools=lambda schemas:NS(ainvoke=invoker))
                invoker=AsyncMock(side_effect=responses)
            else:
                m=model(mode,ainvoke=AsyncMock(side_effect=[
                    NS(content='{"action":"tool","tool":"lookup","args":{"x":1}}'),
                    NS(content='{"action":"final","answer":"done"}')]))
            saved=[]
            async def save(data):saved.append(data)
            with patch.dict(os.environ,AGENT_TOOL_MODE=mode),turn() as scope:
                result=await ReActAgent(model=m).run("q",[t],client.call_tool,save_progress=save)
                self.assertEqual(result["answer"],"done")
                self.assertEqual(result["tool_calls"][0]["result"],"read")
                self.assertEqual(scope.calls,1)
                self.assertEqual(saved[0]["tool_calls"][0]["status"],"started")
                self.assertEqual(saved[1]["tool_calls"][0]["status"],"success")
                prompt = (invoker if mode == "native" else m.ainvoke).await_args_list[0].args[0]
                self.assertEqual(prompt[0][0], "system")
                if mode == "native":
                    self.assertNotIn('"action": "tool"',prompt[0][1])
                    self.assertIn("tool_calls",prompt[0][1])
                    self.assertNotIn("请输出 JSON",prompt[1][1])
                else:
                    self.assertIn('"action": "tool"',prompt[0][1])
        self.assertEqual(handler.await_count,2)

    async def test_rejected_signature_not_retried_and_uncertain_write_stops(self):
        server,client,t,handler=self.make(side="write")
        server.add_hook("before",lambda _:False)
        action=NS(content='{"action":"tool","tool":"lookup","args":{"x":1}}')
        final=NS(content='{"action":"final","answer":"done"}')
        m=model("json",ainvoke=AsyncMock(side_effect=[action,action,final]))
        with patch.dict(os.environ,AGENT_TOOL_MODE="json"):
            result=await ReActAgent(model=m).run("q",[t],client.call_tool)
        self.assertEqual([x["status"] for x in result["tool_calls"]],["rejected"])
        handler.assert_not_awaited()
        server,client,t,handler=self.make(side="write",handler=AsyncMock(side_effect=TimeoutError()))
        m=model("json",ainvoke=AsyncMock(return_value=action))
        with patch.dict(os.environ,AGENT_TOOL_MODE="json"):
            with self.assertRaises(ToolExecutionUncertain):
                await ReActAgent(model=m).run("q",[t],client.call_tool)
        handler.assert_awaited_once()
        m.ainvoke.assert_awaited_once()

    async def test_direct_retrieval_authorization_and_exactly_one_admission(self):
        from core.context_store import context_identity
        from tools.execution import ToolContext, retrieval_scope, execute_retrieval, register_retrieval_tools
        ctx=ToolContext(7,"t","s","kb")
        server=MCPToolServer()
        register_retrieval_tools(server)
        client=MCPToolClient()
        client.connect_local(server)
        with context_identity(7,"t","s"),retrieval_scope(ctx),turn() as root,patch(
                "tools.retrieval_services.get_memory",new_callable=AsyncMock,return_value="owned") as handler:
            with turn("schema_worker"):
                with self.assertRaises(PermissionError):
                    await execute_retrieval("get_memory",context=ctx,query="q")
            self.assertEqual(root.calls,0)
            with turn("memory_worker") as child:
                self.assertEqual(await execute_retrieval("get_memory",context=ctx,query="q"),"owned")
                self.assertEqual(await client.call_tool("get_memory",{"query":"q"}),"owned")
                self.assertEqual(child.calls,2)
            self.assertEqual(root.calls,2)
            self.assertEqual(handler.await_count,2)

    async def test_duplicate_json_keys_and_nan_not_accepted(self):
        agent=ReActAgent(model=model("json"))
        for val in ('{"action":"tool","tool":"a","tool":"b","args":{}}',
                    '{"action":"tool","tool":"a","args":{"x":NaN}}',
                    '{"action":"final","answer":"done","calls":[]}'):
            with self.assertRaises(ValueError):agent._parse_action(val)

if __name__ == "__main__":
    unittest.main()
