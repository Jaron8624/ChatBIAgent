"""P1: exact archive-first warm compaction, local children, RCA and hook boundaries."""
import asyncio
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from cryptography.fernet import Fernet
from core import context_store
from core.collaboration import run_parallel_subtasks, worker_messages, worker_profiles
from core.context_messages import serialize_messages, tool_ids
from core.context_manager import ToolResultTruncator
from governance.context import BusinessContext, business_context
from infra.lifecycle import observe, phase, notify
from memory import session_recovery, warm_summary


class WarmSummaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        for p in (patch.object(context_store, "CONTEXT_STORE_DIR", self.directory),
                  patch.dict(os.environ, {"CONTEXT_STORE_FERNET_KEY": Fernet.generate_key().decode(),
                                             "AGENT_WARM_SUMMARY": "1"})):
            p.start()
            self.addCleanup(p.stop)
        context_store.ContextStore._instance = None
        self.addCleanup(setattr, context_store.ContextStore, "_instance", None)
        self.ctx = BusinessContext(tenant="tenant", user_id=11, domain="analytics",
                                   project="project", role="analyst", policy_hash="version-a")
        self.fixed = {"role": "system", "content": "fixed instructions"}
        self.messages = [self.fixed] + [
            {"role": "user", "content": "早期唯一数字 778899"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "tool-a", "function": {"name": "execute_sql", "arguments": '{"query":"select 1"}'}},
                {"id": "tool-b", "function": {"name": "execute_sql", "arguments": '{"query":"select 2"}'}}]},
            {"role": "tool", "tool_call_id": "tool-a", "content": "1"},
            {"role": "tool", "tool_call_id": "tool-b", "content": "2"},
            {"role": "assistant", "content": "结果完整"}
        ] + [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn-{i} " + "历史数据 "*10}
             for i in range(12)]
        self.manager = session_recovery.SessionManager()
        self.original = copy.deepcopy(self.messages)
        self.threshold = int(self.manager._estimate_tokens(self.messages) / .9)
        self.identity = (11, "tenant", "sid")

    async def asyncTearDown(self):
        warm_summary.invalidate_identity(self.identity)
        await asyncio.sleep(0)

    async def test_archive_exists_before_model_and_exact_prefix_reused(self):
        calls = []
        events = []
        async def summarize(messages):
            # Actual encrypted archive exists before any model work.
            archives = list(self.directory.glob("*.ctx"))
            self.assertTrue(archives)
            raw = Fernet(os.environ["CONTEXT_STORE_FERNET_KEY"].encode()).decrypt(archives[0].read_bytes())
            record = json.loads(raw)
            calls.append(record["content"])
            return NS(content="确认数字778899；工具结果1、2。")
        model = NS(model_name="summary", ainvoke=AsyncMock(side_effect=summarize))
        with context_store.context_identity(*self.identity), business_context(self.ctx), observe(events.append):
            with patch.object(session_recovery, "SESSION_COMPRESS_THRESHOLD", self.threshold):
                early = await self.manager.compress_if_needed("sid", self.messages, model)
                self.assertEqual(early, self.messages)
                key = warm_summary.owner("sid", model)
                await warm_summary._pending[key].task
            with patch.object(session_recovery, "SESSION_COMPRESS_THRESHOLD", 1):
                result = await self.manager.compress_if_needed("sid", self.messages, model)
            summary = next(m for m in result if m.get("context_kind") == "summary")
            archive = json.loads(context_store.get_context_store().read(summary["archive_ref"]))["content"]
        self.assertEqual(archive, calls[0])
        self.assertEqual(model.ainvoke.await_count, 1)
        self.assertIn("778899", summary["content"])
        self.assertEqual(result[0], self.fixed)
        self.assertEqual(result[-6:], self.messages[-6:])
        self.assertEqual(self.messages, self.original)
        raw = [json.loads(line) for line in archive.splitlines()]
        calls, outputs = set(), set()
        for m in raw:
            a, b = tool_ids(m); calls.update(a); outputs.update(b)
        self.assertEqual(calls, outputs)
        self.assertEqual(calls, {"tool-a", "tool-b"})
        self.assertTrue(any(e.phase == "warm_summary_adoption" and e.status == "reused" for e in events))
        self.assertNotIn("778899", str(events))
        with context_store.context_identity(22, "tenant", "sid"):
            with self.assertRaises(PermissionError):
                context_store.get_context_store().read(summary["archive_ref"])

    async def test_append_only_history_summarizes_only_new_archived_suffix(self):
        inputs=[]
        async def summarize(messages):
            inputs.append(messages[-1]["content"].split("本批历史原文：\n", 1)[1])
            return NS(content="rolling summary")
        model=NS(model_name="summary", ainvoke=AsyncMock(side_effect=summarize))
        appended=self.messages + [{"role":"user","content":"new question"},
                                  {"role":"assistant","content":"new answer"}]
        with context_store.context_identity(*self.identity), business_context(self.ctx):
            with patch.object(session_recovery, "SESSION_COMPRESS_THRESHOLD", self.threshold):
                await self.manager.compress_if_needed("sid", self.messages, model)
                await warm_summary._pending[warm_summary.owner("sid", model)].task
            with patch.object(session_recovery, "SESSION_COMPRESS_THRESHOLD", 1):
                result=await self.manager.compress_if_needed("sid", appended, model)
            ref=next(m["archive_ref"] for m in result if m.get("context_kind")=="summary")
            archive=json.loads(context_store.get_context_store().read(ref))["content"]
        self.assertEqual(len(inputs),2)
        self.assertEqual("\n".join(inputs),archive)
        self.assertEqual(inputs[1],serialize_messages(self.messages[-6:-4]))

    async def test_failed_early_archive_does_not_start_model(self):
        model = NS(model_name="summary", ainvoke=AsyncMock())
        with context_store.context_identity(*self.identity), business_context(self.ctx), \
                patch.object(session_recovery, "SESSION_COMPRESS_THRESHOLD", self.threshold), \
                patch.object(context_store.ContextStore, "save", side_effect=OSError("private path")):
            result = await self.manager.compress_if_needed("sid", self.messages, model)
        self.assertEqual(result, self.original)
        model.ainvoke.assert_not_awaited()

    async def test_policy_project_model_and_history_changes_invalidate(self):
        def ctx(**kwargs):
            return BusinessContext(**{**self.ctx.__dict__, **kwargs})
        model = NS(model_name="summary", ainvoke=AsyncMock(return_value=NS(content="warm")))
        changed_model = NS(model_name="other")
        with context_store.context_identity(*self.identity):
            for changed in (ctx(policy_hash="version-b"), ctx(project="other"), ctx(domain="another"),
                            ctx(policy={"allowed_tables":[] })):
                with business_context(self.ctx):
                    key = warm_summary.owner("sid", model)
                    self.assertTrue(warm_summary.schedule(key, [], self.messages, AsyncMock(return_value="old"),
                                                         archive_ref="verified"))
                    await warm_summary._pending[key].task
                with business_context(changed):
                    self.assertNotEqual(warm_summary.owner("sid", model), key)
                self.assertNotIn(key, warm_summary._pending)
            with business_context(self.ctx):
                key = warm_summary.owner("sid", model)
                warm_summary.schedule(key, [], self.messages, AsyncMock(return_value="old"), archive_ref="verified")
                await warm_summary._pending[key].task
                self.assertNotEqual(warm_summary.owner("sid", changed_model), key)
                self.assertNotIn(key, warm_summary._pending)
                key = warm_summary.owner("sid", model)
                for fixed, old in ([{"role": "system", "content": "other fixed"}], self.messages), ([], self.messages[1:]):
                    warm_summary.schedule(key, [], self.messages, AsyncMock(return_value="old"), archive_ref="verified")
                    await warm_summary._pending[key].task
                    self.assertEqual(warm_summary.take(key, fixed, old, require_archive=True), ("", old))
            with business_context(self.ctx):
                self.assertIsNone(warm_summary.owner("another-session", model))
        for other in ((11, "other", "sid"), (22, "tenant", "sid")):
            with context_store.context_identity(*other), business_context(self.ctx):
                self.assertIsNone(warm_summary.owner("sid", model))

    async def test_unarchived_or_pending_result_not_adopted(self):
        key = (self.identity, asyncio.get_running_loop())
        job = AsyncMock(return_value="not authoritative")
        warm_summary.schedule(key, [], self.messages, job)
        await warm_summary._pending[key].task
        self.assertEqual(warm_summary.take(key, [], self.messages, require_archive=True), ("", self.messages))
        task_block = asyncio.Event()
        warm_summary.schedule(key, [], self.messages, task_block.wait, archive_ref="valid")
        task = warm_summary._pending[key].task
        self.assertEqual(warm_summary.take(key, [], self.messages, require_archive=True), ("", self.messages))
        await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(task.cancelled())


class GovernedArchiveTests(unittest.TestCase):
    def setUp(self):
        from dataclasses import replace
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.dir = Path(self.directory.name)
        self.key = Fernet.generate_key()
        self.ctx = BusinessContext(user_id=11, tenant="tenant", domain="sales", project="p",
                                   team="data", role="reader", policy_hash="a",
                                   policy={"allowed_tables":["sales"]})
        self.identity = (11,"tenant","sid")
        for p in (patch.object(context_store,"CONTEXT_STORE_DIR",self.dir),
                  patch.dict(os.environ,{"CONTEXT_STORE_FERNET_KEY":self.key.decode(),
                                            "NEXUSMIND_ENV":"test"})):
            p.start(); self.addCleanup(p.stop)
        context_store.ContextStore._instance=None
        self.addCleanup(setattr,context_store.ContextStore,"_instance",None)
        self.store=context_store.get_context_store()

    def test_governed_paged_archive_encrypted_owner_and_effective_policy_bound(self):
        from dataclasses import replace
        content="sensitive fixture line\n"*550
        with context_store.context_identity(*self.identity), business_context(self.ctx):
            ref=self.store.save(content,source="compress_transcript")
            offset=0; parts=[]
            while offset is not None:
                page=json.loads(self.store.read(ref,offset=offset))
                parts.append(page["content"]); offset=page["next_offset"]
            self.assertEqual("".join(parts),content)
            self.assertNotIn(content.encode(),self.store._path(ref).read_bytes())
        for changed in (replace(self.ctx,project="q"),replace(self.ctx,domain="finance"),
                        replace(self.ctx,policy_hash="b"),replace(self.ctx,role="viewer"),
                        replace(self.ctx,policy={"allowed_tables":[]})):
            with context_store.context_identity(*self.identity), business_context(changed):
                with self.assertRaises(PermissionError):
                    self.store.read(ref)
        with context_store.context_identity(*self.identity):
            with self.assertRaises(PermissionError):
                self.store.read(ref)
        with context_store.context_identity(12,"tenant","sid"), business_context(replace(self.ctx,user_id=12)):
            with self.assertRaises(PermissionError):
                self.store.read(ref)
        with context_store.context_identity(11,"other","sid"), business_context(replace(self.ctx,tenant="other")):
            with self.assertRaises(PermissionError):
                self.store.read(ref)

    def test_legacy_owner_only_ref_is_not_promoted_to_governed_context(self):
        ref="ctx_"+"a"*20
        record={"ref_id":ref,"user_id":11,"tenant_id":"tenant","session_id":"sid","content":"legacy"}
        self.store._path(ref).write_bytes(Fernet(self.key).encrypt(json.dumps(record).encode()))
        with context_store.context_identity(*self.identity):
            self.assertEqual(json.loads(self.store.read(ref))["content"],"legacy")
            offline=self.store.save("offline legacy-compatible")
        with context_store.context_identity(*self.identity), business_context(self.ctx):
            for old_ref in (ref,offline):
                with self.assertRaises(PermissionError):
                    self.store.read(old_ref)
        with patch.dict(os.environ,NEXUSMIND_ENV="production"), context_store.context_identity(*self.identity):
            with self.assertRaises(PermissionError):
                self.store.read(ref)
            with self.assertRaises(PermissionError):
                self.store.save("forbidden")
        # Owner-authorized deletion still erases both old and scoped artifacts
        # without giving a reader access to their content or bypassing policy.
        with context_store.context_identity(*self.identity):
            self.assertEqual(self.store.delete_session_archives(),2)

    def test_guest_scope_can_page_only_inside_same_request_and_scope(self):
        from dataclasses import replace
        guest=replace(self.ctx,user_id=0)
        with context_store.context_identity(0,"tenant","guest"):
            with business_context(guest):
                ref=self.store.save("temporary guest result")
                self.assertEqual(json.loads(self.store.read(ref))["content"],"temporary guest result")
            with business_context(replace(guest,policy_hash="b")):
                with self.assertRaises(PermissionError):
                    self.store.read(ref)
        with context_store.context_identity(0,"tenant","guest"), business_context(guest):
            with self.assertRaises(PermissionError):
                self.store.read(ref)


class RegistryTests(unittest.IsolatedAsyncioTestCase):
    def test_local_context_preserves_fixed_and_pair_boundaries(self):
        fixed = {"role": "developer", "content": "fixed policy"}
        half = [
            {"role": "user", "content":"a"},
            {"role": "assistant", "content":"", "tool_calls":[{"id":"one"}]},
            {"role": "tool", "tool_call_id":"one", "content":"z" * 20000},
            {"role": "assistant", "content":"done"},
            {"role":"user","content":"next"},
            {"role":"assistant","content":"next answer"},
        ]
        messages = [fixed] + half
        before = copy.deepcopy(messages)
        view = worker_messages(messages)
        self.assertEqual(view[0], fixed)
        self.assertEqual(messages, before)
        ids, results = set(), set()
        for m in view:
            a, b = tool_ids(m); ids.update(a); results.update(b)
        self.assertEqual(ids, results)
        self.assertLessEqual(ToolResultTruncator.estimate_tokens(serialize_messages(view)),
                             worker_profiles()["data_worker"]["context_tokens"] // 2)

    async def test_child_result_is_archived_not_truncated_and_checkpoint_is_policy_bound(self):
        with TemporaryDirectory() as tmp, patch.object(context_store, "CONTEXT_STORE_DIR", Path(tmp)), \
             patch.dict(os.environ, {"CONTEXT_STORE_FERNET_KEY": Fernet.generate_key().decode()}):
            context_store.ContextStore._instance = None
            self.addCleanup(setattr, context_store.ContextStore, "_instance", None)
            plan = [{"worker":"data_worker", "query":"q"}]
            saved = {}
            async def save(key,value):
                saved[key] = value; return True
            checkpoints = NS(load_session_snapshot=AsyncMock(side_effect=saved.get), save_session_snapshot=save)
            output = "实际证据" * 5000
            fn = AsyncMock(return_value={"result":output,"tool_events":[{"tool_name":"execute_sql","ok":True}]})
            profile = worker_profiles()["data_worker"]
            first = BusinessContext(user_id=1, tenant="tenant", project="p", policy_hash="a")
            with patch.dict(profile, result_tokens=200), context_store.context_identity(1, "tenant", "sid"):
                with business_context(first):
                    result, = await run_parallel_subtasks(plan, {"data_worker":fn},
                            checkpoints=checkpoints, thread_id="thread")
                    self.assertIn("result_archive_ref", result)
                    ref = result["result_archive_ref"]
                    restored = []
                    offset = 0
                    while offset is not None:
                        page = json.loads(context_store.get_context_store().read(ref, offset=offset))
                        restored.append(page["content"]); offset = page["next_offset"]
                    self.assertEqual("".join(restored), output)
                    self.assertEqual(saved["thread:child:0"]["result"], output)
                    self.assertEqual(result["tool_events"], saved["thread:child:0"]["tool_events"])
                    resumed, = await run_parallel_subtasks(plan, {"data_worker":fn},
                            checkpoints=checkpoints, thread_id="thread")
                    self.assertEqual(resumed["status"], "restored")
                    fn.assert_awaited_once()
                with business_context(BusinessContext(user_id=1, tenant="tenant", project="other", policy_hash="a")):
                    with self.assertRaises(PermissionError):
                        await run_parallel_subtasks(plan, {"data_worker":fn},
                                checkpoints=checkpoints, thread_id="thread")


class RcaAndLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_dynamic_fallback_skips_covered_and_redundant(self):
        from chatbi.root_cause import RootCauseAnalyzer
        plan = {"hypotheses":[{"id":"H1","desc":"one"},{"id":"H2","desc":"two"}],
                "evidence_queries":[
                    {"id":"duplicate", "sql":"select 1", "related_hypotheses":["H1"], "fallback_only":True},
                    {"id":"P1", "sql":"select 1", "related_hypotheses":["H1"]},
                    {"id":"P2", "sql":"select 2", "related_hypotheses":["H2"]},
                    {"id":"skip", "sql":"select 3", "related_hypotheses":["H1"],"fallback_only":True},
                    {"id":"F2a","sql":"select 4","related_hypotheses":["H2"],"fallback_only":True},
                    {"id":"F2b","sql":"select 5","related_hypotheses":["H2"],"fallback_only":True},
                    {"id":"skip2","sql":"select 6","related_hypotheses":["H2"],"fallback_only":True}]}
        queried=[]
        async def gather(items, q):
            queried.append([x["id"] for x in items])
            values={"P1":[[0]], "P2":[[None]], "F2a":[], "F2b":[[44]]}
            return [{**x,"ok":True,"rows":values[x["id"]],"row_count":len(values[x["id"]])} for x in items]
        analyzer = RootCauseAnalyzer.__new__(RootCauseAnalyzer)
        analyzer.planner = NS(plan=AsyncMock(return_value=plan))
        analyzer.gatherer = NS(gather=gather)
        analyzer.synthesizer = NS(synthesize=AsyncMock(return_value="report"))
        events=[]
        with observe(events.append):
            answer=await analyzer.analyze("private question")
        self.assertEqual(queried,[["P1","P2"],["F2a"],["F2b"]])
        self.assertEqual(len(answer["evidence"]),4)
        self.assertNotIn("private", str(events))
        self.assertEqual(sum(e.phase == "rca_fallback" and e.status == "start" for e in events),2)

    async def test_evidence_dispatches_through_guard_interface(self):
        from chatbi.root_cause import EvidenceGatherer
        gatherer=EvidenceGatherer.__new__(EvidenceGatherer)
        guard=AsyncMock(side_effect=[NS(ok=True,sql="SELECT 1",columns=["n"],rows=[[1]],warnings=[]),
                                    NS(ok=False,sql="DELETE FROM x",columns=[],rows=[],warnings=["not readonly"])])
        gatherer.pipeline=NS(run=guard)
        rows=await gatherer.gather([{"id":"E1","sql":"SELECT 1","related_hypotheses":["H1"]},
                                    {"id":"E2","sql":"DELETE FROM x","related_hypotheses":["H2"]}],"why")
        self.assertEqual([r["ok"] for r in rows],[True,False])
        self.assertEqual(guard.await_count,2)

    async def test_sql_guard_live_sqlite_oracle_and_denial(self):
        import sqlite3
        from contextlib import closing
        from chatbi.root_cause import EvidenceGatherer
        from chatbi.sql_guard import SQLGuardPipeline
        from infra.agent_runtime import turn
        from tools.sql_executor import _OLIST_DB_PATH
        path = Path(_OLIST_DB_PATH).resolve()
        if not path.exists():
            self.skipTest("read-only Olist fixture unavailable")
        sql = "SELECT COUNT(*) AS n FROM olist_orders_dataset"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            oracle = conn.execute(sql).fetchone()[0]
        gatherer = EvidenceGatherer.__new__(EvidenceGatherer)
        # Disable LLM repair to test the actual guard and SQLite execution
        # entirely offline, including policy/readonly failures.
        gatherer.pipeline = SQLGuardPipeline(max_repair_rounds=0)
        ctx = BusinessContext(user_id=11, tenant="tenant", policy_hash="read-count",
                              policy={"allowed_tables":["olist_orders_dataset"]})
        plan = [{"id":"E1","sql":sql,"related_hypotheses":["H1"]},
                {"id":"E2","sql":"DELETE FROM olist_orders_dataset","related_hypotheses":["H2"]},
                {"id":"E3","sql":"SELECT COUNT(*) FROM olist_customers_dataset","related_hypotheses":["H3"]}]
        with business_context(ctx), turn():
            rows = await gatherer.gather(plan, "订单数量")
        self.assertTrue(rows[0]["ok"], rows[0].get("warnings"))
        self.assertEqual(rows[0]["rows"], [[oracle]])
        self.assertFalse(rows[1]["ok"])
        self.assertFalse(rows[2]["ok"])
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            self.assertEqual(conn.execute(sql).fetchone()[0], oracle)

    async def test_observer_redaction_timeout_cancel_and_unknown_labels(self):
        records=[]
        with observe(records.append):
            notify("secret query","secret args","secret address",float("nan"))
            with self.assertRaises(TimeoutError):
                with phase("graph_resume"):
                    async with asyncio.timeout(.001):
                        await asyncio.sleep(.1)
            with self.assertRaises(asyncio.CancelledError):
                with phase("subtask",3):
                    raise asyncio.CancelledError()
        self.assertEqual(records[0].phase,"other")
        self.assertEqual(records[0].status,"unknown")
        self.assertEqual(records[0].elapsed_ms,None)
        self.assertEqual([r.status for r in records[1:]],["start","timeout","start","cancelled"])
        self.assertEqual(records[-1].child,3)
        self.assertNotIn("secret",str(records))

