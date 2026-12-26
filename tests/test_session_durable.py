"""Durable session contracts using the real LangGraph scheduler and saver API."""
import os
import sys
import types
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from cryptography.fernet import Fernet
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from core.orchestrator import Orchestrator, AgentState
from infra.graph_checkpointer import GraphCheckpointerManager, checkpoint_thread_id, checkpoint_run_thread_id
from memory.session_recovery import SessionManager


class Registry:
    def __init__(self):
        self.records = {}
        self.pool = self

    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def fetch(self, sql, user, tenant, limit):
        return [{"session_id": sid} for sid, row in self.records.items()
                if row == (user, tenant, "active")][:limit]

    async def get_session_registry_status(self, sid, user, tenant):
        row = self.records.get(sid)
        if not row:
            return None
        return row[2] if row[:2] == (user, tenant) else "owner_mismatch"

    async def register_session_owner(self, sid, user, tenant):
        self.records.setdefault(sid, (user, tenant, "active"))
        return self.records[sid] == (user, tenant, "active")

    async def mark_session_deleted(self, sid, user, tenant):
        if await self.get_session_registry_status(sid, user, tenant) != "active":
            return False
        self.records[sid] = (user, tenant, "deleted")
        return True


class LocalManager(GraphCheckpointerManager):
    def __init__(self):
        super().__init__()
        self.saver = InMemorySaver()
        self.touched = []

    @asynccontextmanager
    async def session_lock(self, thread_id):
        yield

    async def touch_thread(self, thread_id):
        self.touched.append(thread_id)


class DurableSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from governance.context import BusinessContext
        from governance.policy import resolve
        governance=MagicMock()
        governance.context.side_effect=lambda tenant,uid,*args,**kwargs: BusinessContext(
            tenant=tenant,user_id=uid,policy=resolve()[0],policy_hash=resolve()[1])
        governance.active_rules.return_value=[]
        governance_patch=patch('governance.service.get_governance',return_value=governance)
        governance_patch.start()
        self.addCleanup(governance_patch.stop)
        self.graph_manager = LocalManager()
        self.registry = Registry()
        self.sessions = object.__new__(SessionManager)
        self.sessions._initialized = True
        self.environment = patch.dict(os.environ, {
            "GRAPH_CHECKPOINT_FERNET_KEY": Fernet.generate_key().decode(),
            "SESSION_PERSISTENCE_REQUIRED": "true",
            "LONG_TERM_MEMORY_INGEST_ENABLED": "false",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        for p in [
            patch("infra.graph_checkpointer.get_graph_checkpointer_manager", return_value=self.graph_manager),
            patch("infra.postgresql_client.get_postgresql_client", AsyncMock(return_value=self.registry)),
            patch("memory.session_recovery.get_session_manager", AsyncMock(return_value=self.sessions)),
        ]:
            p.start()
            self.addCleanup(p.stop)

    async def save(self, state=None, messages=None):
        return await self.sessions.save_session(
            "sid", 11, messages or [{"role": "user", "content": "original"}],
            state=state, tenant_id="tenant",
        )

    async def test_durable_history_and_list_need_no_cache(self):
        await self.save()
        sid, recovered = await self.sessions.resume_or_create("sid", 11, "tenant")
        self.assertEqual(sid, "sid")
        self.assertEqual(recovered.messages[0]["content"], "original")
        self.assertEqual(recovered.state["persistence_mode"], "durable")
        self.assertFalse(hasattr(self.sessions, '_redis'))
        self.assertEqual([s["session_id"] for s in await self.sessions.list_sessions(11, tenant_id="tenant")], ["sid"])

    async def test_tenant_owner_and_tombstone_survive_cache_loss(self):
        await self.save()
        self.assertIsNone(await self.sessions.resume_session("sid", 12, "tenant"))
        self.assertIsNone(await self.sessions.resume_session("sid", 11, "other"))
        self.assertEqual(await self.sessions.list_sessions(11, tenant_id="other"), [])
        await self.registry.mark_session_deleted("sid", 11, "tenant")
        self.assertIsNone(await self.sessions.resume_session("sid", 11, "tenant"))
        self.assertFalse(await self.save())
        new_sid, session = await self.sessions.resume_or_create("sid", 11, "tenant")
        self.assertNotEqual(new_sid, "sid")
        self.assertIsNone(session)

    async def test_saver_write_failure_does_not_return_cache_success(self):
        with patch.object(self.graph_manager.saver, "aput", AsyncMock(side_effect=RuntimeError("disk failed"))):
            with self.assertRaisesRegex(RuntimeError, "disk failed"):
                await self.save()
        self.assertIsNone(await self.graph_manager.load_session_snapshot(checkpoint_thread_id('sid', 11, 'tenant')))

    async def test_missing_saver_fails_even_with_legacy_opt_out(self):
        self.graph_manager.saver = None
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SESSION_PERSISTENCE_REQUIRED", None)
            with self.assertRaisesRegex(RuntimeError, "checkpointer"):
                await self.save()
        with patch.dict(os.environ, {"SESSION_PERSISTENCE_REQUIRED": "false"}):
            with self.assertRaisesRegex(RuntimeError, "checkpointer"):
                await self.save()

    async def test_updated_durable_state_is_read_directly(self):
        await self.save({"run_status": "running"})
        await self.save({"run_status": "completed"})
        snapshot = await self.sessions.resume_session("sid", 11, "tenant")
        self.assertEqual(snapshot.state["run_status"], "completed")

    async def test_checkpoint_read_uses_aget_tuple_not_saver_aget_state(self):
        thread = checkpoint_thread_id("sid", 11, "tenant")
        await self.save()
        with patch.object(self.graph_manager.saver, "aget_tuple", wraps=self.graph_manager.saver.aget_tuple) as reader:
            snapshot = await self.graph_manager.thread_snapshot(thread, "session")
        self.assertEqual(snapshot.values["session_snapshot"]["session_id"], "sid")
        reader.assert_awaited_once()
        self.assertEqual(reader.call_args.args[0]["configurable"]["checkpoint_ns"], "session")

    async def test_completion_reuses_pending_user_and_excludes_tools(self):
        pending = [{"role": "system", "content": "summary", "context_kind": "summary"},
                   {"role": "user", "content": "query"},
                   {"role": "assistant", "content": "", "tool_calls": [{"name": "sql"}]},
                   {"role": "tool", "content": "private trace"},
                   {"role": "assistant", "content": "answer"}]
        await Orchestrator._save_completed_session_turn(
            self.sessions, session_id="sid", user_id=11, tenant_id="tenant",
            messages=pending, query="query", answer="answer", run_id="run1",
        )
        snapshot = await self.sessions.resume_session("sid", 11, "tenant")
        self.assertEqual(snapshot.messages, [{"role": "user", "content": "query"}, {"role": "assistant", "content": "answer"}])

    async def test_pending_run_recovers_pointer_with_real_graph_and_blank_namespace(self):
        orchestrator = object.__new__(Orchestrator)
        observed = []
        async def capture(run_id,kind,data):
            observed.append((run_id,kind,data))
        async def answer(state):
            await orchestrator._emit("sid","tool_start",{"tool_name":"execute_sql","call_id":"fixture-call","side_effect":"read_only"})
            await orchestrator._emit("sid","tool_result",{"tool_name":"execute_sql","call_id":"fixture-call","side_effect":"read_only","status":"success"})
            return {"final_response":"finished"}
        builder = StateGraph(AgentState)
        builder.add_node("answer", answer)
        builder.add_edge(START, "answer")
        builder.add_edge("answer", END)
        graph = builder.compile(checkpointer=self.graph_manager.saver, interrupt_before=["answer"])
        thread = checkpoint_thread_id("sid", 11, "tenant")
        run_thread = checkpoint_run_thread_id(thread, "run1")
        config = {"configurable": {"thread_id": run_thread, "checkpoint_ns": ""}}
        await graph.ainvoke({"query": "original", "messages": []}, config, durability="sync")
        await self.save({"run_status": "interrupted", "active_run_id": "run1", "active_query": "original",
                         "active_thread_id": run_thread, "active_checkpoint_ns": "", "recoverable": True})
        orchestrator._graph = graph
        status = await orchestrator.execution_status("sid", 11, "tenant")
        self.assertEqual(status["next_nodes"], ["answer"])
        result = await orchestrator.recover_session("sid", 11, "tenant", on_event=capture)
        self.assertEqual([kind for _,kind,_ in observed],["recovery_start","tool_start","tool_result"])
        self.assertTrue(all(run_id == "run1" for run_id,_,_ in observed))
        self.assertEqual(observed[1][2]["call_id"],observed[2][2]["call_id"])
        self.assertEqual(result["turn_status"],"completed")
        self.assertEqual(result["final_response"], "finished")
        self.assertTrue(result["recovered"])
        snapshot = await self.sessions.resume_session("sid", 11, "tenant")
        self.assertEqual([m["role"] for m in snapshot.messages], ["user", "assistant"])
        self.assertEqual(snapshot.state["run_status"], "completed")
        self.assertEqual((await graph.aget_state(config)).next, ())

    async def test_recovery_failure_records_interrupted_boundary(self):
        orchestrator = object.__new__(Orchestrator)
        observed=[]
        async def capture(run_id,kind,data):
            observed.append((run_id,kind))
        async def broken(state):
            raise RuntimeError("fixture interruption")
        builder=StateGraph(AgentState)
        builder.add_node("broken",broken)
        builder.add_edge(START,"broken")
        builder.add_edge("broken",END)
        graph=builder.compile(checkpointer=self.graph_manager.saver,interrupt_before=["broken"])
        thread=checkpoint_thread_id("sid",11,"tenant")
        run_thread=checkpoint_run_thread_id(thread,"run1")
        await graph.ainvoke({"query":"original","messages":[]},{"configurable":{"thread_id":run_thread,"checkpoint_ns":""}},durability="sync")
        await self.save({"run_status":"interrupted","active_run_id":"run1","active_query":"original",
                         "active_thread_id":run_thread,"active_checkpoint_ns":"","recoverable":True})
        orchestrator._graph=graph
        with self.assertRaisesRegex(RuntimeError,"fixture interruption"):
            await orchestrator.recover_session("sid",11,"tenant",on_event=capture)
        self.assertEqual(observed,[("run1","recovery_start"),("run1","recovery_interrupted")])
        snapshot=await self.sessions.resume_session("sid",11,"tenant")
        self.assertEqual(snapshot.state["run_status"],"interrupted")

    async def test_late_interrupted_save_cannot_overwrite_completed_run(self):
        await self.save({"run_status": "completed", "last_run_id": "run1"})
        saved = await self.sessions.save_session("sid", 11, [], tenant_id="tenant",
            state={"run_status": "interrupted", "active_run_id": "run1"}, expected_run_id="run1")
        self.assertFalse(saved)
        self.assertEqual((await self.sessions.resume_session("sid", 11, "tenant")).state["run_status"], "completed")

    async def test_process_compressed_window_preserves_original_history_and_run_isolation(self):
        original = [{"role": "user", "content": "full original question"},
                    {"role": "assistant", "content": "full original answer"}]
        await self.save({"run_status": "completed"}, original)
        builder = StateGraph(AgentState)
        builder.add_node("answer", lambda state: {"final_response": "answer"})
        builder.add_edge(START, "answer")
        builder.add_edge("answer", END)
        orchestrator = object.__new__(Orchestrator)
        orchestrator._graph = builder.compile(checkpointer=self.graph_manager.saver)
        orchestrator._session_callbacks = {}
        orchestrator._emit = AsyncMock()
        orchestrator.monitor = MagicMock()
        window = [{"role": "system", "content": "compressed model window"}]
        modules = {}
        for name, attr, value in [
            ("memory.context_loader", "load_memory_context", AsyncMock(return_value="")),
            ("rag.milvus_client", "get_milvus_client", AsyncMock(return_value=MagicMock())),
            ("chatbi.observability", "archive_and_sample", AsyncMock()),
            ("core.query_rewriter", "QueryRewriter", MagicMock(return_value=types.SimpleNamespace(rewrite=AsyncMock(return_value="query")))),
        ]:
            module = types.ModuleType(name)
            setattr(module, attr, value)
            modules[name] = module
        with patch.dict(sys.modules, modules), patch("core.orchestrator.create_chat_model", MagicMock()), \
                patch.object(self.sessions, "compress_if_needed", AsyncMock(return_value=window)), \
                patch.dict(os.environ, {"OTEL_EXPORTER_OTLP_ENDPOINT": ""}):
            first = await orchestrator.process("query", 11, "sid", tenant_id="tenant")
            second = await orchestrator.process("next query", 11, "sid", tenant_id="tenant")
        # Different root threads prevent the additive message reducer accumulating
        # the previous run's compressed window on the second invocation.
        self.assertEqual(first["messages"], window)
        self.assertEqual(second["messages"], window)
        snapshot = await self.sessions.resume_session("sid", 11, "tenant")
        self.assertEqual(snapshot.messages[:2], original)
        self.assertEqual([m["content"] for m in snapshot.messages[2:]], ["query", "answer", "next query", "answer"])


if __name__ == "__main__":
    unittest.main()
