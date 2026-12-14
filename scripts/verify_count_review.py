"""Replay count plans through the compile node. No generation or model calls."""
import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ["BASE_URL"] = "http://127.0.0.1:1"
os.environ["DASHSCOPE_API_KEY"] = "offline"
os.environ["ORCHESTRATOR_FAST_COUNT"] = "true"

from core.orchestrator import Orchestrator
from chatbi.sql_guard import SQLValidator
from tools.sql_executor import _OLIST_DB_PATH


async def emit(*args, **kwargs):
    pass


async def main():
    if SQLValidator().validate("SELECT count(*) AS order_count FROM olist_orders_dataset"):
        raise RuntimeError("Use the Olist catalog, not a Northwind-bound service")
    agent = object.__new__(Orchestrator)
    agent.monitor = SimpleNamespace(record=lambda *args, **kwargs: None)
    agent._emit = emit
    db = sqlite3.connect(Path(_OLIST_DB_PATH).resolve().as_uri() + "?mode=ro", uri=True)
    records = []
    for expected in ("", "delivered", "shipped", "canceled", "approved"):
        question = "订单量只看" + expected + "状态" if expected else "订单总数"
        gold = db.execute("SELECT count(*) FROM olist_orders_dataset WHERE ?='' OR order_status=?",
                          (expected, expected)).fetchone()[0]
        for actual in ("", "delivered", "shipped", "canceled", "approved"):
            filters = {"order_status": actual} if actual else {}
            sql = "SELECT count(*) AS order_count FROM olist_orders_dataset"
            if actual:
                sql += f" WHERE order_status='{actual}'"
            plan = {"compiled": True, "sql": sql,
                    "ir": {"metrics": ["order_count"], "filters": filters, "dimensions": [], "reasons": []}}
            result = await agent._nl_compile_node({"query": question, "compiled_plan": plan})
            answer = result.get("verified_answer")
            if expected == actual:
                correct = (answer == f"Olist 订单总数为 {gold} 笔" + (f"，状态为 {expected}" if expected else "") + "。"
                           and bool(result.get("tool_events")))
            else:
                correct = (not answer and not result.get("tool_events") and not result.get("error_info")
                           and result.get("compile_status") == "llm_fallback")
            records.append(dict(expected=expected, actual=actual, gold=gold, answer=answer, passed=correct))
    db.close()
    print(json.dumps(records, ensure_ascii=False))
    if not all(record["passed"] for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
