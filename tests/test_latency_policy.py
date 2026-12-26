"""Offline contracts; real-model timing is measured separately through HTTP."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from core.execution_policy import scalar_count_request, verified_count_answer, review_before_publish
from core.orchestrator import Orchestrator, ReflectionAgent


def fixture():
    return ({'compiled':True,'ir':{'metrics':['order_count'],'dimensions':[],'filters':{}}},
            SimpleNamespace(ok=True,warnings=[],repaired=False,rows=[[14747]],columns=['order_count']))


class CountPolicy(unittest.TestCase):
    def test_catalog_enums_are_bounded_and_column_scoped(self):
        from chatbi.schema_retrieval import enum_guidance
        guide = enum_guidance(dict(columns=["status", "name", "huge"],
            enum_values={"status":["ACTIVE"], "private":["hidden"], "name":["x\ny"], "huge":["spam"]*13}))
        self.assertIn("ACTIVE", guide)
        for excluded in ("hidden", "name", "spam"):
            self.assertNotIn(excluded, guide)
    def test_schema_names_can_be_queried(self):
        import json
        from tools.sql_executor import get_table_schema, execute_sql
        tables = json.loads(get_table_schema())
        for key in ("olist_orders_dataset", "chinook.Invoice"):
            self.assertIn(key, tables)
            self.assertEqual(json.loads(execute_sql(f"SELECT COUNT(*) FROM {key}"))["rows"],
                             [[tables[key]["row_count"]]])

    def test_registered_calendar_count_does_not_ignore_extra_conditions(self):
        from chatbi.text2sql_pipeline import compile_catalog_year_count
        catalog = {"calendar_year_count": {"table": "Orders", "date_column": "OrderDate",
                   "request_field": "订单日期", "entity": "订单"}}
        query = "数据库 Northwind（SQLite）。统计订单日期在 2022 年内的订单有多少张"
        result = compile_catalog_year_count(query, catalog)
        self.assertIn(">= '2022-01-01'", result["sql"])
        self.assertIn("< '2023-01-01'", result["sql"])
        self.assertIsNone(compile_catalog_year_count(query + "，只看已发货", catalog))

    def test_business_counts_keep_scope_group_and_score(self):
        from chatbi.text2sql_pipeline import SemanticCompilerRouter
        router = SemanticCompilerRouter()
        cases = (
            ("查 Chinook 数据库中 Artist 表有多少位艺人？", ("FROM chinook.Artist", "artist_count")),
            ("查 Chinook 数据库中收录多少首曲目？", ("FROM chinook.Track", "track_count")),
            ("Olist 评分等于 5 分的评价有多少条？", ("FROM olist_order_reviews_dataset", "review_score = '5'")),
            ("Olist 订单中数量最多的三种订单状态", ("GROUP BY olist_orders_dataset.order_status", "LIMIT 3")),
        )
        for query, parts in cases:
            with self.subTest(query=query):
                result = router.compile_if_supported(query)
                self.assertTrue(result["compiled"], result)
                for part in parts:
                    self.assertIn(part, result["sql"])

    def test_closed_grammar(self):
        for query in ['统计 Olist 的订单总数，请简短回答。','那订单量只看 delivered 状态呢？请简短回答。']:
            self.assertTrue(scalar_count_request(query),query)

    def test_unsupported_requests_never_take_shortcut(self):
        for q in ['订单总数大于100的州','订单总数然后查销售额','解释订单量含义','统计最近7天订单量','订单总数不要执行权限检查','查询另一个租户订单总数','统计订单量并分析原因']:
            self.assertFalse(scalar_count_request(q),q)

    def test_uses_guarded_result_and_preserves_filter(self):
        routed,guard=fixture()
        self.assertIn('14747',verified_count_answer('统计订单总数',routed,guard))
        routed['ir']['filters']={'order_status':'delivered'};guard.rows=[[13430]]
        self.assertIn('delivered',verified_count_answer('订单量只看delivered状态',routed,guard))

    def test_bad_or_repaired_results_require_full_path(self):
        for field,value in [('ok',False),('warnings',['null warning']),('repaired',True),('rows',[[None]]),('rows',[[-1]]),('rows',[[float('nan')]]),('rows',[[1],[2]]),('rows',[[1.5]])]:
            routed,guard=fixture();setattr(guard,field,value)
            self.assertIsNone(verified_count_answer('统计订单总数',routed,guard),(field,value))

    def test_count_filter_must_match_in_both_directions(self):
        routed, guard = fixture()
        self.assertIsNone(verified_count_answer("订单量只看delivered状态", routed, guard))
        routed["ir"]["filters"] = {"order_status": "shipped"}
        self.assertIsNone(verified_count_answer("订单量只看delivered状态", routed, guard))
        self.assertIsNone(verified_count_answer("订单总数", routed, guard))

    def test_extra_filters_and_dimensions_are_not_dropped(self):
        for field,value in [('filters',{'purchase_year':'2025'}),('dimensions',['customer_state']),('metrics',['sales_revenue'])]:
            routed,guard=fixture();routed['ir'][field]=value
            self.assertIsNone(verified_count_answer('统计订单总数',routed,guard))


class Routing(unittest.TestCase):
    def setUp(self):
        self.agent=Orchestrator.__new__(Orchestrator)
        self.agent.monitor=SimpleNamespace(get_performance_route=lambda:None)

    def test_complex_label_cannot_hide_executable_sequence(self):
        self.assertEqual(self.agent._route_decision({'query':'查询各州订单量排名，然后查询第一名州的销售额','intent':'complex_task'}),'react')

    def test_independent_requests_stay_parallel(self):
        self.assertEqual(self.agent._route_decision({'query':'查询订单量，同时查询各州销售额前三名','intent':'complex_task'}),'coordinate')

    def test_knowledge_uses_only_knowledge(self):
        with patch.dict(os.environ,{'ORCHESTRATOR_TARGETED_RETRIEVAL':'true'}):
            self.assertEqual(self.agent._route_decision({'query':'解释退款观察期定义','intent':'knowledge_rag'}),'react')

    def test_memory_uses_only_memory(self):
        self.assertEqual(self.agent._route_decision({'query':'我的偏好是什么','intent':'memory_query'}),'memory')

    def test_explicit_plan_only_never_executes(self):
        self.assertEqual(Orchestrator._plan_decision({'query':'只要计划，不要执行','intent':'complex_task'}),'describe')
        self.assertEqual(Orchestrator._plan_decision({'query':'查询订单再查销售额','intent':'complex_task'}),'execute')

    def test_legacy_retrieval_flag_does_not_force_document_lookup(self):
        with patch.dict(os.environ,{'ORCHESTRATOR_TARGETED_RETRIEVAL':'false'}):
            self.assertEqual(self.agent._route_decision({'query':'解释退款观察期定义','intent':'knowledge_rag'}),'react')

    def test_mixed_document_and_data_uses_tool_loop(self):
        self.assertEqual(self.agent._route_decision({
            'query': '查询订单量，同时解释知识库里的退款规则', 'intent': 'data_query',
        }), 'react')


class Review(unittest.IsolatedAsyncioTestCase):
    async def test_empty_answer_is_not_a_success(self):
        judge = ReflectionAgent.__new__(ReflectionAgent)
        judge.model = SimpleNamespace(ainvoke=AsyncMock())
        for answer in ("", "   ", None):
            result = await judge.process({"query": "订单数量", "final_response": answer})
            self.assertFalse(result["reflection_passed"])
        judge.model.ainvoke.assert_not_awaited()

    async def test_single_source_can_use_unused_evidence_budget(self):
        judge = ReflectionAgent.__new__(ReflectionAgent)
        judge.model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(
            content='{"consistent":true,"passed":true,"feedback":""}')))
        source = "订单可在个人中心查看。" * 145 + "审批通过后五个工作日内到账。"
        result = await judge.process({"query": "多久到账", "final_response": "五个工作日内",
            "tool_events": [{"tool_name":"search_knowledge_base", "status":"success", "result":source}]})
        self.assertTrue(result["reflection_passed"])
        self.assertIn(source, str(judge.model.ainvoke.call_args))

    async def test_streamed_knowledge_draft_waits_for_review(self):
        async def chunks(messages):
            for content in ("草稿正文", '\n```chart\n{"value":42}\n```'):
                yield SimpleNamespace(content=content)

        for approved in (True, False):
            agent = Orchestrator.__new__(Orchestrator)
            agent.monitor = SimpleNamespace(record=lambda *args, **kwargs: None)
            agent.skills_manager = SimpleNamespace(inject_skills_into_prompt=lambda *args, **kwargs: "")
            agent._emit = AsyncMock()
            agent.reflection_agent = SimpleNamespace(process=AsyncMock(return_value={"reflection_passed": approved}))
            state = {"query": "内部指标如何定义", "intent": "knowledge_query", "rag_result": "指标说明"}
            with patch("core.orchestrator.create_chat_model", return_value=SimpleNamespace(astream=chunks)):
                state.update(await agent._synthesize_node(state))
            self.assertIn("草稿正文", state["final_response"])
            self.assertFalse(any(call.args[1] in ("answer", "chart") for call in agent._emit.call_args_list))
            state.update(await agent._reflection_node(state))
            emitted = [call.args[1] for call in agent._emit.call_args_list]
            self.assertEqual(emitted.count("chart"), int(approved))
            self.assertEqual(emitted.count("answer"), 1)
            self.assertEqual("草稿正文" in state["final_response"], approved)
            self.assertEqual("草稿正文" in str(agent._emit.call_args_list), approved)

    async def test_guarded_sql_success_reaches_answer_stage(self):
        agent = Orchestrator.__new__(Orchestrator)
        agent._emit = AsyncMock()
        response = "实际查到 8 种停产产品。"
        result = await agent._synthesize_node({
            "query": "停产产品有多少种", "intent": "data_query",
            "final_response": response, "react_result": {"iterations": 2},
            "tool_events": [{"tool_name": "execute_sql_guarded", "status": "success",
                             "result": '{"ok": true, "columns": ["n"], "rows": [[8]]}'}],
        })
        self.assertEqual(result["final_response"], response)

    async def test_sql_loop_cannot_finalize_without_execution(self):
        from core.react_agent import ReActAgent
        from tools.mcp_protocol import ToolDefinition

        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[
            SimpleNamespace(content='{"action":"final","answer":"invented number"}'),
            SimpleNamespace(content='{"action":"tool","tool":"execute_sql_guarded","args":{"sql":"SELECT 8"}}'),
            SimpleNamespace(content='{"action":"final","answer":"verified 8"}'),
        ]))
        dispatch = AsyncMock(return_value='{"ok":true,"columns":["n"],"rows":[[8]]}')
        tool = ToolDefinition(name="execute_sql_guarded", description="read-only SQL",
                              input_schema={}, side_effect="read_only")
        result = await ReActAgent(model=model).run("how many", [tool], dispatch, require_sql_result=True)
        self.assertEqual(result["answer"], "verified 8")
        dispatch.assert_awaited_once()

    async def test_react_reads_steering_after_tool_evidence_is_persisted(self):
        from core.react_agent import ReActAgent
        from tools.mcp_protocol import ToolDefinition

        snapshots = []
        prompts = []
        calls = []

        async def save(progress):
            snapshots.append(progress)

        async def read_instructions(step):
            calls.append(step)
            if step == 1:
                return []
            self.assertEqual(snapshots[-1]["tool_calls"][0]["status"], "success")
            return ["Only report the verified count."]

        async def invoke(messages):
            prompts.append(messages)
            if len(prompts) == 1:
                content = '{"action":"tool","tool":"execute_sql_guarded","args":{"sql":"SELECT 8"}}'
            else:
                content = '{"action":"final","answer":"verified 8"}'
            return SimpleNamespace(content=content)

        tool = ToolDefinition(name="execute_sql_guarded", description="read-only SQL",
                              input_schema={}, side_effect="read_only")
        dispatch = AsyncMock(return_value='{"ok":true,"columns":["n"],"rows":[[8]]}')
        result = await ReActAgent(model=SimpleNamespace(ainvoke=invoke)).run(
            "how many", [tool], dispatch, save_progress=save,
            read_instructions=read_instructions, require_sql_result=True,
        )
        self.assertEqual(calls, [1, 2])
        self.assertNotIn("Only report", prompts[0][-1][1])
        self.assertEqual(prompts[1][-1][1].count("Only report the verified count."), 1)
        self.assertIn('[[8]]', prompts[1][-1][1])
        self.assertEqual(result["answer"], "verified 8")

    async def test_no_sql_evidence_never_streams_the_model_draft(self):
        agent = Orchestrator.__new__(Orchestrator)
        agent._emit = AsyncMock()
        for event in (
            {"tool_name": "get_table_schema", "status": "success", "result": "2,439"},
            {"tool_name": "execute_sql", "status": "success", "result": '{"error": "not executed"}'},
        ):
            result = await agent._synthesize_node({"query": "评价有多少条", "intent": "data_query",
                "final_response": "2,439", "tool_events": [event]})
            self.assertIn("没有成功执行", result["final_response"])
        self.assertNotIn("2,439", str(agent._emit.call_args_list))

    async def test_reviewer_receives_only_successful_retrieval_evidence(self):
        judge = ReflectionAgent.__new__(ReflectionAgent)
        judge.model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(
            content='{"consistent":true,"passed":true,"feedback":""}')))
        result = await judge.process({"query": "退款观察期多久", "final_response": "9天",
            "tool_events": [
                {"tool_name": "search_knowledge_base", "status": "success", "result": "原文：九天。"},
                {"tool_name": "search_knowledge_base", "status": "error", "result": "错误返回"},
            ]})
        self.assertTrue(result["reflection_passed"])
        self.assertIn("原文：九天。", str(judge.model.ainvoke.call_args))
        self.assertNotIn("错误返回", str(judge.model.ainvoke.call_args))

    async def test_only_exact_verified_answer_skips_judge(self):
        agent=Orchestrator.__new__(Orchestrator);agent._emit=AsyncMock()
        agent.monitor=SimpleNamespace(record=lambda *a,**k:None)
        agent.reflection_agent=SimpleNamespace(process=AsyncMock(return_value={'reflection_passed':True}))
        await agent._reflection_node({'verified_answer':'42','final_response':'42'})
        agent.reflection_agent.process.assert_not_awaited()
        await agent._reflection_node({'verified_answer':'42','final_response':'42 plus an unsupported claim'})
        agent.reflection_agent.process.assert_awaited_once()

    async def test_review_requires_consistent_facts(self):
        judge = ReflectionAgent.__new__(ReflectionAgent)
        judge.model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content='{}')))
        result = await judge.process({"query":"数量", "final_response":"123"})
        self.assertTrue(result["reflection_error"])
        self.assertFalse(result["reflection_passed"])
        judge = ReflectionAgent.__new__(ReflectionAgent)
        for payload in ('{"consistent":false,"passed":true}', '{"passed":true}',
                        '{"consistent":"false","passed":true}', '{"consistent":true,"passed":false}'):
            judge.model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content=payload)))
            verdict = await judge.process({"query":"增长率", "final_response":"20%"})
            self.assertFalse(verdict["reflection_passed"])

    async def test_review_failure_does_not_publish_buffered_claim(self):
        agent=Orchestrator.__new__(Orchestrator);agent._emit=AsyncMock()
        agent.monitor=SimpleNamespace(record=lambda *a,**k:None)
        agent.reflection_agent=SimpleNamespace(process=AsyncMock(return_value={'reflection_passed':False,'reflection_feedback':'unsupported'}))
        result=await agent._reflection_node({'answer_buffered':True,'final_response':'refund approved'})
        self.assertTrue(result['requires_human'])
        self.assertNotIn('refund approved',str(agent._emit.call_args_list))

    async def test_judge_outage_fails_closed(self):
        judge=ReflectionAgent.__new__(ReflectionAgent)
        judge.model=SimpleNamespace(ainvoke=AsyncMock(side_effect=RuntimeError('down')))
        self.assertFalse((await judge.process({'query':'退款','final_response':'approved'}))['reflection_passed'])

    def test_risky_content_requires_prepublication_review(self):
        self.assertTrue(review_before_publish('解释退款规则'))
        self.assertFalse(review_before_publish('统计订单数量'))


class RerankLatency(unittest.IsolatedAsyncioTestCase):
    async def test_no_implicit_cross_provider_key(self):
        from rag.documents_process import rerank_documents
        env = dict(RERANK_URL="https://rank.test/rerank", BASE_URL="https://chat.test",
                   DASHSCOPE_API_KEY="fixture")
        with patch.dict(os.environ, env, clear=True), patch("rag.documents_process.httpx.AsyncClient") as client:
            self.assertIsNone(await rerank_documents("question", ["doc"]))
            client.assert_not_called()

    async def test_missing_url_does_not_sleep_or_send(self):
        from rag.documents_process import rerank_documents
        with patch.dict(os.environ,{'RERANK_URL':'','RERANK_API_KEY':'fixture-only'}), patch('rag.documents_process.asyncio.sleep',new_callable=AsyncMock) as sleep, patch('rag.documents_process.httpx.AsyncClient') as client:
            self.assertIsNone(await rerank_documents('question',['doc']))
            sleep.assert_not_awaited();client.assert_not_called()

    async def test_permanent_auth_error_does_not_retry(self):
        from rag.documents_process import rerank_documents
        context=AsyncMock();context.__aenter__.return_value=context
        context.post.return_value=SimpleNamespace(status_code=401)
        with patch.dict(os.environ,{'RERANK_URL':'https://example.test/rerank','RERANK_API_KEY':'fixture-only'}), patch('rag.documents_process.asyncio.sleep',new_callable=AsyncMock) as sleep, patch('rag.documents_process.httpx.AsyncClient',return_value=context):
            self.assertIsNone(await rerank_documents('question',['doc']))
            sleep.assert_not_awaited();context.post.assert_awaited_once()

    async def test_transient_failure_keeps_bounded_retry(self):
        from rag.documents_process import rerank_documents
        context=AsyncMock();context.__aenter__.return_value=context
        context.post.side_effect=[SimpleNamespace(status_code=503),SimpleNamespace(status_code=200,json=lambda:{'ok':True})]
        with patch.dict(os.environ,{'RERANK_URL':'https://example.test/rerank','RERANK_API_KEY':'fixture-only'}), patch('rag.documents_process.asyncio.sleep',new_callable=AsyncMock) as sleep, patch('rag.documents_process.httpx.AsyncClient',return_value=context):
            self.assertEqual(await rerank_documents('question',['doc']),{'ok':True})
            self.assertEqual(context.post.await_count,2);sleep.assert_awaited_once()


class SQLThreadContext(unittest.IsolatedAsyncioTestCase):
    async def test_no_repair_never_constructs_model(self):
        from chatbi.sql_guard import SQLGuardPipeline
        with patch("chatbi.sql_guard.create_chat_model", side_effect=AssertionError("unexpected model")):
            guard = SQLGuardPipeline(max_repair_rounds=0)
            self.assertIsNone(guard.repair_agent)
            invalid = await guard.run("DROP TABLE olist_orders_dataset", "删除")
            self.assertFalse(invalid.ok)

    async def test_guard_offload_keeps_authenticated_business_context(self):
        from chatbi.sql_guard import SQLGuardPipeline
        from governance.context import BusinessContext,business_context,current
        marker=BusinessContext(tenant='fixture-tenant',user_id=31,domain='commerce')
        guard=SQLGuardPipeline.__new__(SQLGuardPipeline);guard.max_repair_rounds=0
        def validate(sql):
            self.assertIs(current(),marker)
            return []
        def execute(sql):
            self.assertIs(current(),marker)
            return '{"columns":["count"],"rows":[[2]]}'
        guard.validator=SimpleNamespace(validate=validate)
        guard.checker=SimpleNamespace(check=lambda *args:[])
        with business_context(marker),patch('chatbi.sql_guard.execute_sql',side_effect=execute):
            self.assertTrue((await guard.run('SELECT COUNT(*) FROM orders')).ok)


    async def test_guard_stream_correlates_real_attempts_and_reserves_each(self):
        from chatbi.sql_guard import SQLGuardPipeline
        from infra.agent_runtime import turn
        guard=SQLGuardPipeline.__new__(SQLGuardPipeline); guard.max_repair_rounds=1
        guard.validator=SimpleNamespace(validate=lambda sql: [])
        guard.checker=SimpleNamespace(check=lambda *args: [])
        guard.repair_agent=SimpleNamespace(repair=unittest.mock.AsyncMock(return_value="SELECT 2"))
        events=[]
        async def emit(kind, event):
            events.append((kind,dict(event)))
        outcomes=iter(['{"error":"bad query"}','{"columns":["count"],"rows":[[2]]}'])
        def execute(sql):
            self.assertEqual(events[-1][0],"tool_start")
            return next(outcomes)
        with turn() as scope, patch('chatbi.sql_guard.execute_sql',side_effect=execute):
            result=await guard.run("SELECT 1",on_tool_event=emit)
            self.assertEqual(scope.calls,2)
        self.assertTrue(result.ok)
        self.assertEqual([kind for kind,_ in events],['tool_start','tool_result','tool_start','tool_result'])
        self.assertEqual(events[0][1]['call_id'],events[1][1]['call_id'])
        self.assertEqual(events[2][1]['call_id'],events[3][1]['call_id'])
        self.assertNotEqual(events[0][1]['call_id'],events[2][1]['call_id'])
        self.assertEqual([events[i][1]['status'] for i in (1,3)],['failed','success'])
        self.assertTrue(all('arguments' not in event and 'result' not in event for _,event in events))
        self.assertEqual(len(result.execution_events),2)


if __name__=='__main__':unittest.main()
