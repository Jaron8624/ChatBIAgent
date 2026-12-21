"""Offline Olist contract check. Run with backend on PYTHONPATH and the sample DB mounted."""
import asyncio
import hashlib
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import Mock

from chatbi.sql_guard import SQLGuardPipeline
from chatbi.text2sql_pipeline import SemanticCompilerRouter
from governance.context import BusinessContext, business_context
from governance.policy import resolve

# Independently specified inclusive year-month ranges, no calls to production date logic.
CASES = [
    ("2025年订单量", "202501", "202512", "", "", ""),
    ("2025至2026年订单量是多少？", "202501", "202612", "", "", ""),
    ("2026年1月订单量", "202601", "202601", "", "", ""),
    ("2025年第四季度销售额", "202510", "202512", "", "", ""),
    ("2025年11月已取消订单量", "202511", "202511", "", "canceled", ""),
    ("2025年第三季度每月订单数", "202507", "202509", "ym", "", ""),
    ("2025年每月销售额", "202501", "202512", "ym", "", ""),
    ("2026年第一季度各订单状态订单量", "202601", "202603", "order_status", "", ""),
    ("2026年1月订单量环比", "202601", "202601", "", "", "202512"),
    ("2026年2月商品销售额同比", "202602", "202602", "", "", "202502"),
    ("2026年第一季度订单量环比", "202601", "202603", "", "", "202510"),
    ("2025年1月订单量同比", "202501", "202501", "", "", "202401"),
]


def gold(db, q, lo, hi, group, status, base):
    sales = "销售额" in q
    value = "sum(i.price)" if sales else "count(distinct o.order_id)"
    src = "olist_orders_dataset o"
    if sales:
        src += " join olist_order_items_dataset i on o.order_id=i.order_id"
    ym = "strftime('%Y%m',o.order_purchase_timestamp)"
    key = "strftime('%Y-%m',o.order_purchase_timestamp)" if group == "ym" else group
    sql = f"select {key + ',' if key else ''}{value} from {src} where {ym} between ? and ?"
    if status:
        sql += " and o.order_status='canceled'"
    if group:
        sql += " group by 1 order by 1"
    rows = [list(r) for r in db.execute(sql, (lo, hi))]
    if base:
        end = str(int(base) + int(hi) - int(lo))
        rows[0].append(db.execute(sql, (base, end)).fetchone()[0])
    return rows


async def run(graph_mode):
    path = Path("data/olist.sqlite")
    db = sqlite3.connect(path.as_uri() + "?mode=ro" if path.is_absolute() else "file:data/olist.sqlite?mode=ro", uri=True)
    router = SemanticCompilerRouter()
    guard = SQLGuardPipeline(0)
    if graph_mode:
        from core.orchestrator import Orchestrator, _stream_callback
        agent = object.__new__(Orchestrator)
        agent.monitor = Mock()
        graph = agent._build_graph()
        async def emit(kind, data):
            if kind == "chart":
                charts.append(data["option"])
            if kind == "answer":
                chunks.append(data["content"])
        _stream_callback.set(emit)
    records = []
    with business_context(BusinessContext(policy=resolve()[0])):
        for case in CASES:
            q = case[0]
            expected = gold(db, *case)
            start = time.perf_counter()
            rows, answer, chunks, charts = [], "", [], []
            if graph_mode:
                state = await graph.ainvoke(dict(query=q, user_id=0, session_id="calendar-test", messages=[]))
                assert state["reflection_passed"] and state["final_response"] == "".join(chunks), q
                assert len(state["tool_events"]) == 1, q
                rows = json.loads(state["tool_events"][0]["result"])["rows"]
                answer = state["final_response"].split("```chart")[0]
                if case[3]:
                    assert len(charts) == 1 and charts[0]["xAxis"]["data"] == [r[0] for r in expected]
                    assert charts[0]["series"][0]["data"] == [round(r[1], 2) for r in expected]
                else:
                    assert not charts
            else:
                route = router.compile_if_supported(q)
                if route["compiled"]:
                    result = await guard.run(route["sql"], q)
                    if result.ok:
                        rows = result.rows
            ms = round(1000 * (time.perf_counter() - start), 2)
            if graph_mode:
                rows = [r[:-2] for r in rows]
            def same(x, y):
                return math.isclose(x, y, abs_tol=0.0001) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else x == y
            ok = len(rows) == len(expected) and all(
                len(row) == len(ref) and all(same(x, y) for x, y in zip(row, ref))
                for row, ref in zip(rows, expected))
            if graph_mode:
                if case[-1] == "202401":
                    ok &= "暂不计算" in answer
                else:
                    for row in expected:
                        for v in row:
                            ok &= (f"{v:,.2f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else v) in answer
                    if case[-1]:
                        x, y = expected[0]
                        ok &= f"{(x-y)/y:+.2%}" in answer
            records.append(dict(question=q, sql_result=rows, expected=expected, ok=ok, elapsed_ms=ms, answer=answer))
        if graph_mode:
            for q in ("2025年净销售额", "2025年退款后销售额", "2025年实际到账销售额"):
                state = await graph.ainvoke(dict(query=q, user_id=0, session_id="clarify", messages=[]))
                assert state["intent"] == "clarify" and "退款" in state["final_response"]
                assert not state.get("tool_events")
    report = dict(db_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), graph=graph_mode,
                  passed=sum(r["ok"] for r in records), cases=records)
    print(json.dumps(report, ensure_ascii=False))
    if graph_mode and report["passed"] != len(CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(run("--graph" in sys.argv))
