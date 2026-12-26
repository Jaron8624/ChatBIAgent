"""P2 owner-scoped cache, admission, recovery and protocol contracts.
Run in the isolated P2 Docker network. P2_TEST_PG_DSN must refer to a disposable DB.
No provider or external service is contacted; SQL data are temporary SQLite files.
"""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace as NS
from uuid import uuid4

from governance.context import BusinessContext, business_context
from infra import agent_runtime as ar
from infra.session_events import SessionEventJournal, TurnReceipt, TurnRequestConflict
from tools import sql_executor


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_parent_children_share_atomic_tool_and_model_limits(self):
        profiles = {**ar.PROFILES, "main": {**ar.PROFILES["main"], "calls": 5, "models": 4}}
        admitted = []
        async def child(n):
            with ar.turn("data_worker") as local:
                await asyncio.sleep(0)
                try:
                    await ar.reserve_tool("execute_sql")
                except ar.LimitExceeded:
                    self.assertEqual(local.calls, 0)
                else:
                    admitted.append(("tool", n))
                await asyncio.sleep(0)
                try:
                    await ar.reserve_model(10)
                except ar.LimitExceeded:
                    self.assertEqual(local.models, 0)
                else:
                    admitted.append(("model", n))
        with patch.object(ar, "PROFILES", profiles), patch.dict(os.environ, TURN_TOKEN_LIMIT="100"), ar.turn() as root:
            await ar.reserve_tool("get_table_schema")
            await ar.reserve_model(10)
            await asyncio.gather(*(child(i) for i in range(16)))
            self.assertEqual((root.calls, root.models, root.tokens), (5, 4, 40))
            self.assertEqual(sum(t == "tool" for t, _ in admitted), 4)
            self.assertEqual(sum(t == "model" for t, _ in admitted), 3)
            with self.assertRaises(ar.LimitExceeded):
                root.admit("execute_sql")
        self.assertIsNone(ar.active.get())

    async def test_denial_and_expiry_do_not_charge_ancestors(self):
        with ar.turn() as root:
            with ar.turn("schema_worker") as child:
                with self.assertRaises(PermissionError):
                    await ar.reserve_tool("execute_sql")
                self.assertEqual((root.calls, child.calls), (0, 0))
                root.deadline_epoch = time.time() - 1
                with self.assertRaisesRegex(ar.LimitExceeded, "turn_timeout"):
                    await ar.reserve_model(1)
                self.assertEqual((root.models, child.models), (0, 0))

    async def test_usage_records_unknowns_cost_and_unrecorded(self):
        with patch.dict(os.environ, {"TURN_TOKEN_LIMIT": "1000", "LLM_INPUT_USD_PER_1K": "1", "LLM_OUTPUT_USD_PER_1K": "2"}), ar.turn() as root:
            with ar.turn("data_worker") as child:
                await ar.reserve_model(100)
                await ar.record_model_usage(model="m", input_tokens=10, output_tokens=5, total_tokens=None, status="success", reserved_tokens=100)
                await ar.reserve_model(100)
                await ar.record_model_usage(model="m", input_tokens=None, output_tokens=None, total_tokens=None, status="failed", reserved_tokens=100)
                await ar.reserve_model(100)
                self.assertEqual(child.models, 3)
            x = root.snapshot()
            self.assertEqual((x["reserved_tokens"], x["provider_total_tokens"], x["usage_records"]), (300, 15, 2))
            self.assertEqual((x["missing_usage"], x["unrecorded_attempts"], x["missing_cost"]), (1, 1, 1))
            self.assertFalse(x["usage_complete"])
            self.assertFalse(x["cost_complete"])
            self.assertAlmostEqual(x["estimated_cost"], .02)
            self.assertEqual(x["outcomes"], {"success": 1, "failed": 1})

    async def test_actual_overrun_plus_live_reservation_must_not_admit_past_cap(self):
        # One completed provider overruns its estimate while another attempt is
        # still live (or lost before reporting after a crash). The latter must
        # retain its reservation; aggregate max(reservations,actual) loses it.
        with patch.dict(os.environ, TURN_TOKEN_LIMIT="150"), ar.turn() as root:
            with ar.turn("data_worker"):
                await ar.reserve_model(40)
                await ar.record_model_usage(model="m", input_tokens=50, output_tokens=40, total_tokens=90, status="success", reserved_tokens=40)
            with ar.turn("data_worker"):
                await ar.reserve_model(40)
            self.assertEqual((root.snapshot()["reserved_tokens"],root.snapshot()["provider_total_tokens"],root.snapshot()["overrun_tokens"],root.snapshot()["charged_tokens"]),(80,90,50,130))
            with self.assertRaises(ar.LimitExceeded):
                await ar.reserve_model(30)  # actual 90 + unrecorded 40 + new 30 = 160 > 150

    async def test_partial_provider_usage_known_input_is_minimum_charge(self):
        # Missing output and total remain unknown in reporting, but known input
        # alone is a lower bound on spend, not zero for budget admission.
        with patch.dict(os.environ, TURN_TOKEN_LIMIT="150"), ar.turn() as root:
            await ar.reserve_model(40)
            await ar.record_model_usage(model="m",input_tokens=100,output_tokens=None,total_tokens=None,status="failed",reserved_tokens=40)
            self.assertEqual(root.snapshot()["provider_input_tokens"],100)
            self.assertFalse(root.snapshot()["usage_complete"])
            self.assertEqual(root.snapshot()["charged_tokens"],100)
            with self.assertRaises(ar.LimitExceeded):
                await ar.reserve_model(51)

    async def test_real_route_passes_attempt_specific_reservation_to_usage(self):
        from infra.model_route import Route
        response=NS(usage_metadata={"input_tokens":80,"output_tokens":10,"total_tokens":90})
        provider=NS(model_name="p2-test-unique-"+uuid4().hex,ainvoke=AsyncMock(return_value=response))
        with patch.dict(os.environ, TURN_TOKEN_LIMIT="150"), patch("infra.model_route._reserve_options",return_value=({},40,1)), ar.turn() as root:
            await Route(provider).ainvoke(["mock"])
            self.assertEqual((root.snapshot()["reserved_tokens"],root.snapshot()["overrun_tokens"],root.snapshot()["charged_tokens"]),(40,50,90))
            await ar.reserve_model(40)
            with self.assertRaises(ar.LimitExceeded):
                await Route(provider).ainvoke(["not dispatched"])
            provider.ainvoke.assert_awaited_once()

    async def test_reservation_is_persisted_before_handler_and_expired_graph_not_invoked(self):
        saved = []
        manager = NS(load_session_snapshot=AsyncMock(return_value=None), save_session_snapshot=AsyncMock(side_effect=lambda _, x: saved.append(x.copy()) or True))
        async def graph_run(*args, **kwargs):
            await ar.reserve_tool("execute_sql")
            self.assertEqual(saved[-1]["calls"], 1)
            await ar.reserve_model(70)
            self.assertEqual(saved[-1]["reserved_tokens"], 70)
            return {"ok": True}
        with ar.turn():
            result = await ar.invoke_graph(NS(ainvoke=graph_run), {}, {"configurable": {"thread_id": "test:run:id"}}, manager)
        self.assertEqual(result["execution_budget"]["calls"], 1)
        manager.load_session_snapshot.return_value = {"deadline_epoch": time.time() - 1, "calls": 1, "models": 1, "tokens": 70}
        blocked = NS(ainvoke=AsyncMock())
        with ar.turn():
            with self.assertRaisesRegex(ar.LimitExceeded, "turn_timeout"):
                await ar.invoke_graph(blocked, None, {"configurable": {"thread_id": "test:run:id"}}, manager)
        blocked.ainvoke.assert_not_awaited()

    async def test_budget_ledger_failure_prevents_async_dispatch(self):
        manager = NS(load_session_snapshot=AsyncMock(return_value=None), save_session_snapshot=AsyncMock(return_value=False))
        graph = NS(ainvoke=AsyncMock())
        with ar.turn():
            with self.assertRaisesRegex(ar.LimitExceeded, "reservation_not_saved"):
                await ar.invoke_graph(graph, {}, {"configurable": {"thread_id": "test:run:id"}}, manager)
        graph.ainvoke.assert_not_awaited()


class CacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.main = str(Path(self.tmp.name) / "main.sqlite")
        self.extra = str(Path(self.tmp.name) / "extra.sqlite")
        for path, table in ((self.main, "t"), (self.extra, "u")):
            with sqlite3.connect(path) as conn:
                conn.execute(f"CREATE TABLE {table}(v INTEGER)")
                conn.execute(f"INSERT INTO {table} VALUES (1)")
        self.ctx = BusinessContext(tenant="tenant-a", user_id=42, domain="d", project="p", team="team", role="member",
                                   policy={"allowed_tables": ["t", "chinook.u"]}, policy_hash="h1")
        for p in (patch.object(sql_executor, "_OLIST_DB_PATH", self.main), patch.object(sql_executor, "_CHINOOK_DB_PATH", self.extra),
                  patch.dict(os.environ, {"TURN_SQL_CACHE": "1", "NEXUSMIND_ENV": "production"})):
            p.start(); self.addCleanup(p.stop)

    def test_identity_policy_and_session_context_own_real_cache(self):
        variants = [replace(self.ctx, **{name: value}) for name, value in (
            ("tenant", "b"), ("user_id", 43), ("domain", "other"), ("project", "other"), ("team", "other"),
            ("role", "owner"), ("policy_hash", "h2"))]
        with ar.turn() as root, patch.object(sql_executor, "_execute_checked", wraps=sql_executor._execute_checked) as exe:
            ar.bind_session("s1")
            for context in [self.ctx] + variants:
                with business_context(context):
                    for _ in range(2):
                        self.assertEqual(json.loads(sql_executor.execute_sql("SELECT v FROM t"))["rows"], [[1]])
            self.assertEqual(exe.call_count, 8)
            self.assertEqual(root.hits, 8)
            ar.bind_session("s2")
            with business_context(self.ctx):
                sql_executor.execute_sql("SELECT v FROM t")
            self.assertEqual(exe.call_count, 9)

    async def test_shared_cache_children_permission_and_side_effect_invalidation(self):
        async def child():
            with ar.turn("data_worker"):
                return json.loads(sql_executor.execute_sql("SELECT v FROM t"))["rows"]
        with ar.turn() as root, business_context(self.ctx), patch.object(sql_executor, "_execute_checked", wraps=sql_executor._execute_checked) as exe:
            ar.bind_session("s")
            self.assertEqual(json.loads(sql_executor.execute_sql("SELECT v FROM t"))["rows"], [[1]])
            self.assertEqual(await asyncio.gather(*(child() for _ in range(3))), [[[1]]] * 3)
            self.assertEqual((exe.call_count, root.hits, root.calls), (1, 3, 4))
            restricted = replace(self.ctx, policy={"allowed_tables": []})  # deliberately SAME hash: policy must run before cache lookup
            with business_context(restricted):
                self.assertIn("table_outside_business_domain", json.loads(sql_executor.execute_sql("SELECT v FROM t"))["error"])
            with ar.turn("schema_worker"):
                with self.assertRaises(PermissionError):
                    sql_executor.execute_sql("SELECT v FROM t")
            self.assertEqual(root.hits, 3)
            with ar.tool_execution("synthetic_write", "write"):
                pass
            self.assertEqual(await child(), [[1]])
            self.assertEqual(exe.call_count, 2)

    async def test_mcp_role_and_policy_preflight_even_on_cache_hit(self):
        from tools.mcp_protocol import MCPToolServer, ToolDefinition
        server=MCPToolServer()
        seen=[]
        def handler(sql):
            seen.append(sql)
            return sql_executor.execute_sql(sql)
        server.register_tool(ToolDefinition(name="execute_sql",description="read fixture",input_schema={"type":"object","properties":{"sql":{"type":"string"}},"required":["sql"],"additionalProperties":False},handler=handler,side_effect="read_only"))
        args={"sql":"SELECT v FROM t"}
        with ar.turn() as root,business_context(self.ctx),patch.object(sql_executor,"_execute_checked",wraps=sql_executor._execute_checked) as exe:
            a=await server.call_tool("execute_sql",args)
            self.assertFalse(a["result"]["isError"])
            with ar.turn("data_worker"):
                b=await server.call_tool("execute_sql",args)
                self.assertFalse(b["result"]["isError"])
            self.assertEqual(exe.call_count,1)
            self.assertEqual(root.calls,2)  # MCP admission and SQL adapter must not charge twice
            with ar.turn("schema_worker"):
                denied=await server.call_tool("execute_sql",args)
                self.assertIn("error",denied)
            with business_context(replace(self.ctx,policy={"allowed_tables":["t"],"denied_tools":["execute_sql"]})):
                denied=await server.call_tool("execute_sql",args)
                self.assertIn("error",denied)
            self.assertEqual(len(seen),2)
            self.assertEqual(root.hits,1)

    def test_sql_engine_honors_scope_deadline_not_only_default_query_timeout(self):
        # Real SQLite long recursive read, bounded by a short independent timeout
        # so a failure never leaves a long-running operation on the machine.
        sql = "WITH RECURSIVE counter(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM counter WHERE x<100000000) SELECT SUM(x) FROM counter"
        with ar.turn() as root, business_context(self.ctx), patch.dict(os.environ, SQL_EXECUTION_TIMEOUT_SECONDS="0.40", TURN_SQL_CACHE="0"):
            root.deadline_epoch = time.time()+0.06
            start=time.monotonic()
            out=json.loads(sql_executor.execute_sql(sql))
            elapsed=time.monotonic()-start
            self.assertIn("error",out)
            self.assertLess(elapsed,0.25, f"SQLite ignored remaining turn deadline; elapsed={elapsed:.3f}s")

    def test_sqlite_lock_wait_inherits_deadline(self):
        writer=sqlite3.connect(self.main)
        try:
            writer.execute("BEGIN EXCLUSIVE")
            writer.execute("UPDATE t SET v=8")
            with ar.turn() as root, business_context(self.ctx), patch.dict(os.environ, SQL_EXECUTION_TIMEOUT_SECONDS="0.40", TURN_SQL_CACHE="0"):
                root.deadline_epoch=time.time()+0.07
                start=time.monotonic();out=json.loads(sql_executor.execute_sql("SELECT v FROM t"));elapsed=time.monotonic()-start
                self.assertIn("error",out)
                self.assertLess(elapsed,0.30, f"SQLite lock wait exceeded owner deadline: {elapsed:.3f}s")
        finally:
            writer.rollback();writer.close()

    def test_datafile_stamp_and_wal_journal_bypass_real_sqlite(self):
        with ar.turn() as root, business_context(self.ctx), patch.object(sql_executor, "_execute_checked", wraps=sql_executor._execute_checked) as exe:
            sql = "SELECT v FROM chinook.u"
            self.assertEqual(json.loads(sql_executor.execute_sql(sql))["rows"], [[1]])
            sql_executor.execute_sql(sql)
            with sqlite3.connect(self.extra) as w:
                w.execute("UPDATE u SET v=2")
            self.assertEqual(json.loads(sql_executor.execute_sql(sql))["rows"], [[2]])
            self.assertEqual(exe.call_count, 2)
            writer = sqlite3.connect(self.main)
            try:
                writer.execute("PRAGMA journal_mode=WAL").fetchone()
                writer.execute("UPDATE t SET v=7"); writer.commit()
                self.assertTrue(Path(self.main + "-wal").exists())
                for _ in range(2):
                    self.assertEqual(json.loads(sql_executor.execute_sql("SELECT v FROM t"))["rows"], [[7]])
                self.assertEqual(exe.call_count, 4)
                writer.execute("UPDATE t SET v=8"); writer.commit()
                self.assertEqual(json.loads(sql_executor.execute_sql("SELECT v FROM t"))["rows"], [[8]])
            finally:
                writer.close()
            self.assertEqual(root.hits, 1)

    def test_no_cache_for_time_dependent_failed_and_expired_reads(self):
        with ar.turn() as root, business_context(self.ctx), patch.object(sql_executor, "_execute_checked", wraps=sql_executor._execute_checked) as exe:
            for statement in ("SELECT random()", "SELECT CURRENT_TIMESTAMP", "SELECT date('now')", "SELECT unknown_column FROM t"):
                for _ in range(2):
                    sql_executor.execute_sql(statement)
            self.assertEqual(exe.call_count, 8)
            self.assertEqual(root.hits, 0)
            clock = [100.0]
            with patch.object(ar, "monotonic", side_effect=lambda: clock[0]):
                # Patch only after turn start; remaining() uses the true deadline as well.
                sql_executor.execute_sql("SELECT v FROM t")
                clock[0] += 1
                sql_executor.execute_sql("SELECT v FROM t")
                clock[0] += 3
                sql_executor.execute_sql("SELECT v FROM t")
            self.assertEqual(exe.call_count, 10)
            self.assertEqual(root.hits, 1)

    def test_cache_disabled_and_unknown_identity_does_not_bypass_production_policy(self):
        with ar.turn(), patch.dict(os.environ, TURN_SQL_CACHE="0"), patch.object(sql_executor, "_execute_checked", wraps=sql_executor._execute_checked) as exe:
            with business_context(self.ctx):
                for _ in range(2): sql_executor.execute_sql("SELECT v FROM t")
            self.assertEqual(exe.call_count, 2)
            self.assertIn("sql_requires_business_context", json.loads(sql_executor.execute_sql("SELECT v FROM t"))["error"])
            self.assertEqual(exe.call_count, 2)


class ProjectionTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def entries():
        events = [dict(type="user", content="q"), dict(type="session", session_id="s", run_id="r"),
                  dict(type="tool_start", tool_name="execute_sql", call_id="call:/雪"),
                  dict(type="answer", content="a"), dict(type="tool_result", tool_name="execute_sql", call_id="call:/雪", status="error"),
                  dict(type="error", code="tool_failed"), dict(type="finished", status="failed")]
        return [dict(id=n, turn_id="r", event=e) for n, e in zip((1, 4, 8, 19, 20, 26, 30), events)]

    def test_midpage_projection_ids_and_failed_terminal(self):
        source = self.entries()
        all_items = ar.project("s", source)
        self.assertEqual(ar.project("s", source[3:]), all_items[3:])
        self.assertEqual(all_items[2]["logical_item_id"], all_items[4]["logical_item_id"])
        self.assertNotEqual(all_items[2]["item_id"], all_items[4]["item_id"])
        self.assertEqual([v["cursor"] for v in all_items], [1,4,8,19,20,26,30])
        self.assertEqual(all_items[-2]["status"], "failed")
        self.assertEqual(all_items[-1]["status"], "failed")
        self.assertTrue(all_items[-1]["terminal"])
        self.assertEqual(all_items[-1]["logical_item_id"], all_items[-2]["logical_item_id"])
        continuation = ar.project("s", [
            {"id":31,"turn_id":"run","event":{"type":"recovery_start"}},
            {"id":32,"turn_id":"run","event":{"type":"recovered","status":"failed"}},
        ])
        self.assertEqual([item["status"] for item in continuation],["resuming","failed"])
        self.assertTrue(continuation[-1]["terminal"])
        self.assertEqual(continuation[0]["logical_item_id"],continuation[1]["logical_item_id"])

    async def test_record_stream_legacy_and_opt_in(self):
        events = [v["event"] for v in self.entries()[1:]]
        async def frames():
            for e in events:
                yield f"data: {json.dumps(e)}\n\n"
        for typed in (False, True):
            journal = SessionEventJournal(1, "x")
            journal.append = AsyncMock(side_effect=[1,4,8,19,20,26,30])
            receipt = NS(bind=AsyncMock(), finish=AsyncMock())
            out = [frame async for frame in journal.record_stream(frames(), "q", typed=typed, receipt=receipt)]
            payloads = [json.loads(next(l[6:] for l in frame.splitlines() if l.startswith("data: "))) for frame in out]
            self.assertEqual([{k:v for k,v in p.items() if k != "item"} for p in payloads], events)
            self.assertEqual(all("item" in p for p in payloads), typed)
            self.assertIn(": prev 4", out[1])
            receipt.finish.assert_awaited_once_with("failed")
            if typed:
                self.assertEqual(payloads[1]["item"]["logical_item_id"], payloads[3]["item"]["logical_item_id"])


@unittest.skipUnless(os.getenv("P2_TEST_PG_DSN"), "requires disposable isolated P2 Postgres")
class PostgresContracts(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from cryptography.fernet import Fernet
        from infra.graph_checkpointer import GraphCheckpointerManager
        self.env = patch.dict(os.environ, {"GRAPH_CHECKPOINT_FERNET_KEY": Fernet.generate_key().decode(), "NEXUSMIND_ENV":"development"}, clear=False)
        self.env.start(); self.addCleanup(self.env.stop)
        from psycopg import AsyncConnection
        async with await AsyncConnection.connect(os.environ["P2_TEST_PG_DSN"]) as setup:
            await setup.execute("""CREATE TABLE IF NOT EXISTS nexusmind_session_registry(
                session_id VARCHAR(128) PRIMARY KEY,user_id INT NOT NULL,
                tenant_id VARCHAR(160) NOT NULL DEFAULT 'default',
                status VARCHAR(16) NOT NULL DEFAULT 'active' CHECK(status IN ('active','deleted')),
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP, deleted_at TIMESTAMP NULL)""")
        self.manager = GraphCheckpointerManager()
        await self.manager.initialize(os.environ["P2_TEST_PG_DSN"])
        self.addAsyncCleanup(self.manager.close)
        self.sid = uuid4().hex
        async with self.manager.pool.connection() as c:
            await c.execute("CREATE TABLE IF NOT EXISTS nexusmind_session_registry(session_id VARCHAR(128) PRIMARY KEY,user_id INT NOT NULL,tenant_id VARCHAR(160) NOT NULL DEFAULT 'default',status VARCHAR(16) NOT NULL DEFAULT 'active')")
            await c.execute("INSERT INTO nexusmind_session_registry(session_id,user_id,tenant_id) VALUES(%s,42,'t')", (self.sid,))
        self.patcher = patch("infra.session_events.get_graph_checkpointer_manager", return_value=self.manager)
        self.patcher.start(); self.addCleanup(self.patcher.stop)

    async def test_real_pg_resume_keeps_reservation_actual_missing_and_deadline(self):
        from infra.graph_checkpointer import checkpoint_thread_id, checkpoint_run_thread_id
        thread = checkpoint_run_thread_id(checkpoint_thread_id(self.sid,42,"t"), "rid")
        config = {"configurable":{"thread_id":thread}}
        async def first(*args,**kwargs):
            await ar.reserve_model(60)
            await ar.record_model_usage(model="mock", input_tokens=55, output_tokens=35,total_tokens=90,status="success",reserved_tokens=60)
            await ar.reserve_tool("execute_sql")
            await ar.reserve_model(40)  # interrupted before provider usage callback
            return {}
        with patch.dict(os.environ, TURN_TOKEN_LIMIT="200"), ar.turn():
            before = (await ar.invoke_graph(NS(ainvoke=first), {}, config, self.manager))["execution_budget"]
        self.assertEqual(before["unrecorded_attempts"],1)
        persisted = await self.manager.load_session_snapshot(thread+":reservations")
        self.assertEqual(persisted, before)
        async def resumed(*args,**kwargs):
            self.assertEqual(ar.budget_snapshot()["reserved_tokens"],100)
            self.assertEqual(ar.budget_snapshot()["provider_total_tokens"],90)
            self.assertEqual(ar.budget_snapshot()["overrun_tokens"],30)
            self.assertEqual(ar.budget_snapshot()["charged_tokens"],130)
            with self.assertRaises(ar.LimitExceeded):
                await ar.reserve_model(71)
            await ar.reserve_model(50)
            await ar.record_model_usage(model="mock",input_tokens=None,output_tokens=None,total_tokens=None,status="failed",reserved_tokens=50)
            return {}
        with patch.dict(os.environ, TURN_TOKEN_LIMIT="500"), ar.turn():
            after = (await ar.invoke_graph(NS(ainvoke=resumed), None, config, self.manager))["execution_budget"]
        self.assertEqual((after["reserved_tokens"],after["provider_total_tokens"],after["calls"],after["models"],after["token_limit"]),(150,90,1,3,200))
        self.assertEqual((after["overrun_tokens"],after["charged_tokens"]),(30,180))
        self.assertEqual((after["missing_usage"],after["unrecorded_attempts"]),(1,1))
        self.assertLessEqual(after["deadline_epoch"],before["deadline_epoch"])

    async def test_real_pg_event_page_item_ids_and_principal_isolation(self):
        journal = SessionEventJournal(42,"t")
        source = ProjectionTests.entries()
        ids=[]
        for row in source:
            ids.append(await journal.append(self.sid,"r",row["event"]))
        self.assertEqual(len(set(ids)),len(ids))
        duplicate = await journal.append(self.sid,"r",source[-1]["event"])
        self.assertEqual(duplicate,ids[-1])
        with self.assertRaisesRegex(RuntimeError,"conflicting_turn_event"):
            await journal.append(self.sid,"r",dict(type="finished",status="completed"))
        p1=await journal.page(self.sid,0,3);p2=await journal.page(self.sid,p1["after"],20)
        self.assertTrue(p1["has_more"]);self.assertFalse(p2["has_more"])
        full=ar.project(self.sid,p1["events"]+p2["events"]);mid=ar.project(self.sid,p2["events"])
        self.assertEqual(full[3:],mid)
        self.assertEqual(full[2]["logical_item_id"],mid[1]["logical_item_id"])
        self.assertEqual(full[-1]["status"],"failed")
        self.assertIsNone(await SessionEventJournal(43,"t").page(self.sid,0,20))
        self.assertIsNone(await SessionEventJournal(42,"other").page(self.sid,0,20))
        self.assertIsNone(await SessionEventJournal(43,"t").append(self.sid,"r",dict(type="answer",content="bad")))
        # Exercise actual API function without opening a network port/provider.
        from api import replay_session_events
        old = await replay_session_events(self.sid,items=False,after=ids[2],limit=20,user_info={"user_id":42,"tenant_id":"t"})
        new = await replay_session_events(self.sid,items=True,after=ids[2],limit=20,user_info={"user_id":42,"tenant_id":"t"})
        self.assertEqual(old["version"],1);self.assertIn("events",old);self.assertNotIn("items",old)
        self.assertEqual(new["protocol"],"items-v2");self.assertNotIn("events",new)
        self.assertEqual(new["items"], ar.project(self.sid,old["events"]))
        self.assertEqual(old["after"],new["after"])

    async def test_real_pg_request_receipts_one_dispatch_and_owner_policy(self):
        request=uuid4();ctx=BusinessContext(tenant="t",user_id=42,domain="d",project="p",policy_hash="h")
        body={"query":"test", "request_id":str(request),"protocol":"items-v2"}
        async def attempt():
            try: return await TurnReceipt.begin(42,"t",request,body,ctx)
            except TurnRequestConflict as e:return e
        out=await asyncio.gather(*(attempt() for _ in range(5)))
        winners=[x for x in out if isinstance(x,TurnReceipt)];self.assertEqual(len(winners),1)
        self.assertTrue(all(x.code=="duplicate_turn" for x in out if isinstance(x,TurnRequestConflict)))
        receipt=winners[0];await receipt.bind(self.sid,receipt.run_id);await receipt.finish("failed")
        with self.assertRaises(TurnRequestConflict) as cm:
            await TurnReceipt.begin(42,"t",request,{**body,"protocol":"legacy"},ctx)
        self.assertEqual(cm.exception.receipt["status"],"failed")
        self.assertEqual(cm.exception.receipt["session_id"],self.sid)
        with self.assertRaises(TurnRequestConflict) as cm:
            await TurnReceipt.begin(42,"t",request,body,replace(ctx,policy_hash="new"))
        self.assertEqual(cm.exception.code,"request_id_conflict")
