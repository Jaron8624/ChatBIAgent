"""Run inside an isolated backend with a fixed Northwind snapshot and demo identity."""
import argparse
import asyncio
import hashlib
import json
import sqlite3
import statistics
import sys
import time
import uuid
from pathlib import Path

import httpx

CASES = [
    ("巴西客户有多少家？", "SELECT COUNT(*) FROM Customers WHERE Country='Brazil'"),
    ("未停产且库存为零的产品有多少种？", "SELECT COUNT(*) FROM Products WHERE Discontinued=0 AND UnitsInStock=0"),
    ("1998 年 3 月下单的订单数是多少？", "SELECT COUNT(*) FROM Orders WHERE substr(OrderDate,1,7)='1998-03'"),
    ("从未下单的客户一共有多少位？", "SELECT COUNT(*) FROM Customers c WHERE NOT EXISTS (SELECT 1 FROM Orders o WHERE o.CustomerID=c.CustomerID)"),
    ("运费大于 100 且发往法国的订单有多少笔？", "SELECT COUNT(*) FROM Orders WHERE Freight>100 AND ShipCountry='France'"),
    ("来自美国的供应商一共供应多少种产品？", "SELECT COUNT(*) FROM Products JOIN Suppliers USING(SupplierID) WHERE Country='USA'"),
    ("至少分配到三个不同 Territory 的员工有几人？", "SELECT COUNT(*) FROM (SELECT EmployeeID FROM EmployeeTerritories GROUP BY EmployeeID HAVING COUNT(DISTINCT TerritoryID)>=3)"),
    ("下过至少 20 笔订单的客户有多少位？", "SELECT COUNT(*) FROM (SELECT CustomerID FROM Orders WHERE CustomerID IS NOT NULL GROUP BY CustomerID HAVING COUNT(*)>=20)"),
]


JOIN_CASES = [
    ("德国客户在2022年下了多少笔订单？按下单时间算，不看收货国家。", "SELECT COUNT(*) FROM Orders WHERE CustomerID IN (SELECT CustomerID FROM Customers WHERE Country='Germany') AND substr(OrderDate,1,4)='2022'"),
    ("至少负责两个不同 Region 的员工有多少位？按 Territory 归属的上级区域去重。", "SELECT COUNT(*) FROM (SELECT EmployeeID FROM EmployeeTerritories JOIN Territories USING(TerritoryID) GROUP BY EmployeeID HAVING COUNT(DISTINCT RegionID)>=2)"),
    ("2021 年下单且包含至少三种不同产品的订单有多少笔？", "SELECT COUNT(*) FROM (SELECT OrderID FROM [Order Details] WHERE OrderID IN (SELECT OrderID FROM Orders WHERE substr(OrderDate,1,4)='2021') GROUP BY OrderID HAVING COUNT(DISTINCT ProductID)>=3)"),
    ("买过饮料类（Beverages）但从未买过海鲜类（Seafood）的客户有多少人？按客户编号去重。", "WITH sales AS (SELECT DISTINCT CustomerID, CategoryName FROM Orders JOIN [Order Details] USING(OrderID) JOIN Products USING(ProductID) JOIN Categories USING(CategoryID) WHERE CustomerID IS NOT NULL) SELECT COUNT(*) FROM (SELECT CustomerID FROM sales WHERE CategoryName='Beverages' EXCEPT SELECT CustomerID FROM sales WHERE CategoryName='Seafood')"),
    ("至少负责两个不同 Territory 的员工有多少位？按 Territory 编号去重，不按上级区域。", "SELECT COUNT(*) FROM (SELECT EmployeeID FROM EmployeeTerritories GROUP BY EmployeeID HAVING COUNT(DISTINCT TerritoryID)>=2)"),
    ("只看2022年3月下单的订单，当月买过饮料类（Beverages）但当月没有买过海鲜类（Seafood）的客户有多少人？按客户编号去重。", "WITH sales AS (SELECT DISTINCT CustomerID, CategoryName FROM Orders JOIN [Order Details] USING(OrderID) JOIN Products USING(ProductID) JOIN Categories USING(CategoryID) WHERE CustomerID IS NOT NULL AND substr(OrderDate,1,7)='2022-03') SELECT COUNT(*) FROM (SELECT CustomerID FROM sales WHERE CategoryName='Beverages' EXCEPT SELECT CustomerID FROM sales WHERE CategoryName='Seafood')"),
]


def scalar(db, sql):
    rows = db.execute(sql).fetchmany(2)
    if len(rows) != 1 or len(rows[0]) != 1:
        raise ValueError("expected one cell")
    return rows[0][0]


def score(result, events, db):
    expected = result["expected"]
    result.update(ex=False, correct=False)
    sql = [item for item in events if item["tool_name"] in ("execute_sql_guarded", "execute_sql")
           and item["status"] == "success"]
    if not sql:
        raise ValueError("missing SQL")
    tool = sql[-1]
    if not tool.get("call_id") or tool["call_id"] not in result["calls"]:
        raise ValueError("unmatched call")
    payload = tool.get("result")
    data = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(data, dict) or data.get("ok") is not True or data.get("error"):
        raise ValueError("missing successful SQL payload")
    result["sql"] = data.get("sql") or tool["arguments"]["sql"]
    rows = data.get("rows")
    result["ex"] = (rows == [[expected]] and type(rows[0][0]) in (int, float)
                    and scalar(db, result["sql"]) == expected)
    answer = result["answer"].strip().replace("**", "")
    result["correct"] = bool(result["ex"] and result["finished"] and not result["error"]
                             and answer.rstrip("。.") in {str(expected), f"{expected:,}"})


async def attempt(client, manager, db, args, index):
    from infra.graph_checkpointer import checkpoint_thread_id
    question, gold = CASES[index % len(CASES)]
    expected = scalar(db, gold)
    sid = "eval-" + uuid.uuid4().hex
    query = "数据库 Northwind（SQLite）。" + question + "请只输出一个整数。"
    result = dict(index=index, question=question, expected=expected, ex=False, correct=False,
                  finished=False, answer="", calls=[], error=None)
    start = time.perf_counter()
    try:
        async with asyncio.timeout(65):
            async with client.stream("POST", args.base + "/chat/orchestrate/stream",
                                     json={"query": query, "session_id": sid}) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    kind = event["type"]
                    if kind == "answer":
                        result.setdefault("first_s", time.perf_counter() - start)
                        result["answer"] += event.get("content", "")
                    elif kind == "tool_result":
                        result["calls"].append(event.get("call_id"))
                    elif kind == "finished":
                        result["finished"] = True
                        sid = event["session_id"]
                    elif kind == "error":
                        result["error"] = "stream_error"
        result["seconds"] = time.perf_counter() - start
        snapshot = await manager.load_session_snapshot(checkpoint_thread_id(sid, args.user, "default"))
        if not snapshot or snapshot["session_id"] != sid or snapshot["user_id"] != args.user or snapshot["tenant_id"] != "default":
            raise ValueError("missing scoped evidence")
        events = snapshot["state"]["last_execution_evidence"]["tool_events"]
        score(result, events, db)
    except Exception as error:
        result["error"] = result["error"] or type(error).__name__ + (":" + str(error) if type(error) is ValueError else "")
    result.setdefault("seconds", time.perf_counter() - start)
    return result


async def main(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
    from infra.graph_checkpointer import GraphCheckpointerManager
    if args.repeat < 1 or args.concurrency < 1:
        raise ValueError("repeat and concurrency must be positive")
    snapshot = Path(args.db).resolve(strict=True)
    db = sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    for _, gold in CASES:
        scalar(db, gold)
    manager = GraphCheckpointerManager()
    await manager.initialize()
    headers = {"x-user-id": str(args.user), "x-tenant-id": "default", "x-user-role": "admin"}
    limit = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(headers=headers, timeout=65, trust_env=False) as client:
        (await client.get(args.base + "/health/ready")).raise_for_status()
        with open(args.output, "x", encoding="utf8") as stream:
            print(json.dumps(dict(db=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                                  cases=hashlib.sha256(json.dumps(CASES).encode()).hexdigest(),
                                  config=vars(args))), file=stream, flush=True)

            async def run(index):
                async with limit:
                    result = await attempt(client, manager, db, args, index)
                    print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
                    print(index, result["correct"], result["error"], round(result["seconds"], 2), flush=True)
                    return result

            results = await asyncio.gather(*(run(index) for index in range(len(CASES)*args.repeat)))
    await manager.close()
    print(dict(total=len(results), ex=sum(row["ex"] for row in results),
               correct=sum(row["correct"] for row in results),
               mean=statistics.mean(row["seconds"] for row in results)))
    if not all(row["correct"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--db", default="/app/northwind-eval/northwind.db")
    parser.add_argument("--base", required=True, help="Isolated Northwind service URL, including proxy prefix")
    parser.add_argument("--user", type=int, default=9192362)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--suite", choices=("scalar", "joins"), default="scalar")
    options = parser.parse_args()
    if options.suite == "joins":
        CASES = JOIN_CASES
    asyncio.run(main(options))
