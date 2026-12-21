"""Run only inside the isolated test container. Real HTTP, fixed test principals."""
import json
import socket
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
import httpx
import uvicorn
from fastapi import FastAPI, APIRouter
from governance import api
from governance.service import GovernanceService
from harness.store import HarnessStore


def check_graph(retired=False):
    import asyncio
    from unittest.mock import Mock, patch
    from core.orchestrator import Orchestrator
    from governance.context import business_context
    engine = object.__new__(Orchestrator)
    engine.monitor = Mock()
    svc = api.get_governance()
    with business_context(svc.context("lab",8,"commerce")), patch("governance.service.get_governance", return_value=svc):
        state = asyncio.run(engine._build_graph().ainvoke(dict(
            query="运行已审核查询：月度订单", user_id=8, tenant_id="lab", session_id="asset", messages=[])))
    if retired:
        assert state["intent"] == "clarify" and not state.get("tool_events")
    else:
        assert "10,756" in state["final_response"] and len(state["tool_events"]) == 1


def concurrency(client):
    from concurrent.futures import ThreadPoolExecutor
    def call(n):
        principal, expected = [("lab-8",10756),("limited-7",10007),("other-7",None)][n%3]
        response=client.post("/governance/commerce/studio/query",headers={"fixture":principal},
            json=dict(metric="orders",start="2025-01-01",end="2026-01-01",grain="month"),timeout=40)
        if expected is None:
            assert response.status_code == 403
        else:
            if response.status_code!=200:
                raise AssertionError(response.status_code)
            assert sum(row["value"] or 0 for row in response.json()["result"]["rows"])==expected
        return response.status_code
    with ThreadPoolExecutor(6) as pool:
        results=list(pool.map(call,range(30)))
    assert results == [200,200,403]*10
    return results


def exercise(client):
    results = []
    def post(op, user=8, tenant="lab", **data):
        t = time.perf_counter()
        r = client.post("/governance/commerce/studio/" + op, json=data,
                        headers={"fixture": f"{tenant}-{user}"})
        results.append([op, r.status_code, round(1000*(time.perf_counter()-t), 2)])
        return r.json().get("result", r.json())

    spec = dict(metric="orders", start="2025-01-01", end="2026-01-01", grain="month")
    data = post("query", **spec)
    if results[-1][1] == 404:
        for op in ["catalog","save","search","approve","run","subscribe","check","retire","drill"]:
            post(op)
        raise AssertionError(results)
    db = sqlite3.connect("file:data/olist.sqlite?mode=ro", uri=True)
    gold = db.execute("select substr(order_purchase_timestamp,1,7),count(distinct order_id) from olist_orders_dataset where order_purchase_timestamp like '2025-%' group by 1 order by 1").fetchall()
    assert [(r["period"], r["value"]) for r in data["rows"]] == gold, str(data)[:180]
    assert data["rows"][-1]["cumulative"] == 10756
    assert data["rows"][2]["moving3"] == round(sum(x[1] for x in gold[:3])/3,2)
    assert post("query", **dict(spec, grain="quarter", fiscal_start=4))["rows"][0]["period"] == "FY2024-Q4"
    assert len(post("query", **dict(spec, grain="week"))["rows"]) == 53
    assert post("query", **dict(spec, start="2024-12-01"))["missing_days"] >= 31
    assert post("query", **dict(spec, metric="sales"))["rows"][0]["value"] == round(db.execute("select sum(price) from olist_order_items_dataset where order_id in (select order_id from olist_orders_dataset where order_purchase_timestamp like '2025-01-%')").fetchone()[0],2)
    a = post("save", title="月度订单", spec=spec)
    key = a["id"]
    post("approve", id=key, version=1)
    assert results[-1][1] == 403
    post("approve", user=7, id=key, version=1)
    assert results[-1][1] == 200
    post("approve", user=7, id=key, version=1)
    assert results[-1][1] == 409
    assert post("search", text="订单")[0]["id"] == key
    assert post("run", id=key)["rows"] == data["rows"]
    check_graph()
    catalog = post("catalog")
    assert len(catalog) >= 5 and all("tables" in item for item in catalog)
    history = post("impact",metric="orders")
    assert isinstance(history,list) and key in [item["id"] for item in history], results[-1]
    assert post("lookup",title="月度订单")["rows"] == data["rows"]
    post("lookup",title="月度订")
    assert results[-1][1] == 404
    assert sum(x["value"] for x in post("drill", id=key, period="2025-01")["groups"]) == 664
    post("run", tenant="other", id=key)
    assert results[-1][1] in (403,404)
    post("query", **spec, sql="select 1")
    assert results[-1][1] == 400
    post("subscribe", id=key, threshold=800)
    from chatbi.studio import scan_watches
    assert scan_watches(api.get_governance()) == 1
    assert len(post("inbox")) == 1
    alert = post("check", id=key)
    assert alert["triggered"] and alert["value"] == 631
    assert post("check", id=key)["event"] == alert["event"]
    media = client.post("/governance/media/studio/query", headers={"fixture":"lab-8"},
                        json=dict(spec, metric="invoices", start="2022-01-01"))
    inbox = post("inbox")
    if media.status_code != 200 or results[-1][1] != 200:
        raise AssertionError(("media/inbox", media.status_code, results[-1][1]))
    invoice = sqlite3.connect("file:data/chinook.sqlite?mode=ro",uri=True)
    assert sum(r["value"] or 0 for r in media.json()["result"]["rows"]) == invoice.execute("select count(*) from Invoice where InvoiceDate >= '2022-01-01'").fetchone()[0]
    assert len(inbox) == 1
    assert post("inbox", user=7) == []
    post("resolve", id=alert["event"], version=1)
    assert results[-1][1] == 200
    assert post("inbox") == []
    post("query", **dict(spec,metric="invoices"))
    assert results[-1][1] == 403
    assert post("follow", id=key, period="2025-01", grain="day")["rows"][-1]["cumulative"] == 664
    post("follow", id=key, period="2024-12", grain="day")
    assert results[-1][1] == 400
    assert post("watch_status", id=key)["threshold"] == 800
    post("unsubscribe",id=key,version=1)
    assert scan_watches(api.get_governance()) == 0
    post("subscribe",id=key,version=2,threshold=700)
    assert post("watch_status",id=key)["version"] == 3
    post("retire", user=7, id=key, version=2)
    assert results[-1][1] == 200
    post("run", id=key)
    assert results[-1][1] == 409
    post("check", id=key)
    assert results[-1][1] == 409
    assert scan_watches(api.get_governance()) == 0
    check_graph(True)
    post("lookup",title="月度订单")
    assert results[-1][1] == 404
    limited = post("query", user=7, tenant="limited", **spec)
    actual = sum(r["value"] or 0 for r in limited["rows"])
    expected = db.execute("select count(*) from olist_orders_dataset where order_status='delivered' and order_purchase_timestamp like '2025-%'").fetchone()[0]
    assert actual == expected, (actual, expected)
    post("query", user=7, tenant="limited", **dict(spec,metric="canceled"))
    assert results[-1][1] in (400,403)
    post("query", user=7, tenant="limited", **dict(spec,metric="sales"))
    assert results[-1][1] in (400,403)
    cohort = post("cohort", **spec)
    if results[-1][1] != 200:
        raise AssertionError(("cohort",results[-1][1]))
    def buyers(month):
        return {r[0] for r in db.execute("select customer_unique_id from olist_customers_dataset join olist_orders_dataset using(customer_id) where order_purchase_timestamp like ?",(month+"%",))}
    jan, feb = buyers("2025-01"), buyers("2025-02")
    assert cohort["returning"] == len(jan & feb)
    assert cohort["buyers"] == len(jan)
    report = post("insights", **spec)
    assert report["forecast"] == round(sum(x[1] for x in gold[-3:])/3,2)
    assert sum(r["delta"] for r in report["drivers"]) == gold[-1][1]-gold[-2][1]
    assert report["funnel"][0]["count"] == 10756
    assert report["backtest_n"] == 9
    assert report["mae"] == 391 and report["previous_period_mae"] == 523.11
    assert report["funnel"][-1]["count"] == db.execute("select count(*) from olist_orders_dataset where order_purchase_timestamp like '2025-%' and order_approved_at is not null and order_delivered_carrier_date is not null and order_delivered_customer_date is not null").fetchone()[0]
    assert post("query", **dict(spec,grain="business_week",week_start=7))["rows"][0]["period"] == "2024-12-29"
    draft = post("save",title="临时验证",spec=spec)
    post("approve",user=7,id=draft["id"],version=1,valid_days=0)
    assert results[-1][1] == 400
    post("approve",user=7,id=draft["id"],version=1,valid_days=1)
    assert results[-1][1] == 200
    svc = api.get_governance()
    item = svc.get(draft["id"],"lab","commerce")
    svc.put(draft["id"],"lab","commerce","analysis",dict(item["payload"],expires_at="2000-01-01T00:00:00+00:00"),2)
    post("run",id=draft["id"])
    assert results[-1][1] == 409
    print(json.dumps(dict(requests=results, concurrent=concurrency(client), covered_orders=actual, cohort=cohort, insights=report, media_status=media.status_code)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d, socket.socket() as sock:
        svc = GovernanceService(HarnessStore("sqlite:///"+str(Path(d)/"probe.db")))
        svc.create_domain("lab","commerce",7,{})
        svc.grant("lab",7,"commerce",8,"member")
        svc.create_domain("lab","media",7,{})
        svc.grant("lab",7,"media",8,"member")
        svc.create_domain("limited","commerce",7,{"data_projection":{
            "olist_orders_dataset":{"columns":["order_id","order_purchase_timestamp"],
                                    "equals":{"order_status":"delivered"}}}})
        api.get_governance = lambda: svc
        app = FastAPI()
        router = APIRouter()
        api.register_governance_api(router)
        app.include_router(router)

        @app.middleware("http")
        async def principal(req, call_next):
            tenant, user = req.headers["fixture"].split("-")
            req.state.user = dict(tenant_id=tenant,user_id=int(user),role="editor")
            return await call_next(req)

        sock.bind(("127.0.0.1",0))
        server = uvicorn.Server(uvicorn.Config(app,log_level="error"))
        thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(.02)
        try:
            with httpx.Client(base_url="http://127.0.0.1:"+str(sock.getsockname()[1]),trust_env=False) as client:
                exercise(client)
        finally:
            server.should_exit = True
            thread.join(3)
            svc.engine.dispose()
