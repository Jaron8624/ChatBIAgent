"""Domain-specific execution paths that can resolve a question before classification."""
import json
import re
import time
from uuid import uuid4
from infra.agent_runtime import reserve_tool, tool_execution

from core.execution_policy import enabled, scalar_count_request


async def resolve(state, query, effective, session_id, start, emit):
    from chatbi.schema_retrieval import query_catalog
    from chatbi import explore_chat as analysis
    scope = [state.get(k) for k in ("tenant_id", "user_id", "session_id", "business_domain", "policy_hash")]
    previous = state.get("previous_analysis") or {}
    if previous.get("scope") != scope or previous.get("version") != analysis.VERSION:
        previous = {}
    if not query_catalog(query) and analysis.related(query.strip(), previous):
        from infra.async_io import run_blocking
        try:
            follow = previous if analysis.is_followup(query.strip()) else None
            hint = await analysis.propose(query)
            spec = analysis.plan(query, follow, hint)
            spec["scope"] = scope
            sql_start = time.monotonic()
            call_id = uuid4().hex
            await reserve_tool("execute_sql")
            await emit(session_id, "tool_start", {"tool_name":"execute_sql","call_id":call_id,"side_effect":"read_only"})
            try:
                with tool_execution("execute_sql", "read_only", admitted=True):
                    answer, sql, rows, labels = await run_blocking(analysis.execute, spec)
            except BaseException:
                await emit(session_id, "tool_result", {"tool_name":"execute_sql","call_id":call_id,
                           "status":"failed","side_effect":"read_only"})
                raise
            if len(spec["groups"]) == 1 and spec["order"]:
                spec["values"] = [str(row[0]) for row in rows]
        except (PermissionError, ValueError, KeyError) as exc:
            msg = str(exc) if isinstance(exc, analysis.Clarify) else "无法按当前权限和表结构核实结果，请检查可用的业务维度。"
            await emit(session_id, "node_complete", {"node":"supervisor", "clarify":True})
            return {"intent":"clarify", "final_response":msg}
        elapsed = (time.monotonic()-sql_start)*1000
        evidence = json.dumps({"columns":labels, "rows":rows, "row_count":len(rows)}, ensure_ascii=False)
        await emit(session_id, "tool_result",{"tool_name":"execute_sql","call_id":call_id,
                   "duration_ms":elapsed,"status":"success","side_effect":"read_only"})
        await emit(session_id, "intent", {"intent":"data_query", "source":"ontology"})
        await emit(session_id, "answer", {"content":answer})
        await emit(session_id, "node_complete", {"node":"supervisor", "latency_ms":(time.time()-start)*1000})
        return {"intent":"data_query", "final_response":answer, "verified_answer":answer,
                "analysis_plan":spec, "compiled_sql":sql,
                "tool_events":[{"tool_name":"execute_sql", "tool_type":"business","call_id":call_id,
                                "arguments":{"sql":sql}, "duration_ms":elapsed,
                                "status":"success", "side_effect":"read_only",
                                "result_summary":evidence,"result":evidence}]}
    if match := re.fullmatch(r"运行已审核查询[：:]\s*(.{1,80})", query.strip()):
        from chatbi.studio import chat_asset
        from infra.async_io import run_blocking
        try:
            call_id = uuid4().hex
            await reserve_tool("run_approved_asset")
            await emit(session_id, "tool_start",{"tool_name":"run_approved_asset","call_id":call_id,"side_effect":"read_only"})
            try:
                with tool_execution("run_approved_asset","read_only",admitted=True):
                    answer, evidence = await run_blocking(chat_asset, match[1].strip(),
                        state.get("tenant_id", "default"), state["user_id"])
            except BaseException:
                await emit(session_id, "tool_result",{"tool_name":"run_approved_asset","call_id":call_id,
                           "status":"failed","side_effect":"read_only"})
                raise
        except (KeyError, PermissionError, ValueError):
            await emit(session_id, "node_complete", {"node":"supervisor", "clarify":True})
            return {"intent":"clarify", "final_response":"请在当前业务域的指标工作台核对查询名称、审批状态及权限。"}
        elapsed = (time.time()-start)*1000
        await emit(session_id,"tool_result",{"tool_name":"run_approved_asset","call_id":call_id,
                   "duration_ms":elapsed,"status":"success","side_effect":"read_only"})
        await emit(session_id, "intent", {"intent":"data_query", "source":"approved_asset"})
        await emit(session_id, "answer", {"content":answer})
        await emit(session_id, "node_complete", {"node":"supervisor", "latency_ms":elapsed})
        return {"intent":"data_query", "final_response":answer, "verified_answer":answer,
                "tool_events":[{"tool_name":"run_approved_asset", "tool_type":"business","call_id":call_id,
                                "arguments":{"id":evidence["asset_id"]}, "duration_ms":elapsed,
                                "status":"success", "side_effect":"read_only",
                                "result":json.dumps(evidence,ensure_ascii=False)}]}
    catalog = query_catalog(effective)
    if catalog and re.search(r"多少|总数|数量|统计|计算|求和|找出|最多|降序|列出", effective):
        from chatbi.text2sql_pipeline import compile_catalog_year_count
        compiled = compile_catalog_year_count(effective, catalog)
        elapsed = (time.time() - start) * 1000
        await emit(session_id, "intent", {"intent": "data_query", "confidence": 1.0})
        await emit(session_id, "node_complete", {"node": "supervisor", "latency_ms": elapsed, "intent": "data_query"})
        return {"intent": "data_query", "intent_confidence": 1.0, "compiled_plan": compiled}
    from chatbi.calendar_assets import match_calendar, sales_clarification
    if not catalog and query == effective and (question := sales_clarification(query)):
        await emit(session_id, "intent", {"intent": "clarify", "confidence": 1.0})
        await emit(session_id, "node_complete", {"node": "supervisor", "latency_ms": (time.time()-start)*1000, "clarify": True})
        return {"intent": "clarify", "intent_confidence": 1.0, "final_response": question}
    if not catalog and query == effective and match_calendar(query):
        from chatbi.text2sql_pipeline import SemanticCompilerRouter
        from infra.async_io import run_blocking
        routed = await run_blocking(SemanticCompilerRouter(include_bounds=True).compile_if_supported, query)
        if routed.get("asset"):
            await emit(session_id, "intent", {"intent": "data_query", "confidence": 1.0, "source": routed["asset"]["id"]})
            await emit(session_id, "node_complete", {"node": "supervisor", "latency_ms": (time.time()-start)*1000})
            return {"intent": "data_query", "intent_confidence": 1.0, "compiled_plan": routed}
    if enabled('ORCHESTRATOR_FAST_COUNT') and scalar_count_request(effective):
        from chatbi.text2sql_pipeline import SemanticCompilerRouter
        from infra.async_io import run_blocking
        routed = await run_blocking(SemanticCompilerRouter().compile_if_supported, effective)
        if routed.get('compiled') and routed.get('ir',{}).get('metrics') == ['order_count']:
            elapsed=(time.time()-start)*1000
            await emit(session_id, 'intent', {'intent':'data_query','confidence':1.0,'latency_ms':elapsed,'source':'closed_count_grammar'})
            await emit(session_id, 'node_complete', {'node':'supervisor','latency_ms':elapsed,'intent':'data_query'})
            return {'intent':'data_query','intent_confidence':1.0,'compiled_plan':routed}
