"""Paid DeepSeek review replay, using only verified public Northwind fixture rows."""
import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from core.reflection import ReflectionAgent


def samples(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()[1:]]
    selected = [row for row in rows if row["schema"]]
    if sorted(row["index"] for row in selected) != list(range(6)):
        raise ValueError("expected six Northwind join fixtures")
    for row in sorted(selected, key=lambda item: item["index"]):
        value = row["expected"]
        if not row["ex"] or not row["correct"] or row["answer"].strip() != str(value):
            raise ValueError("unverified fixture")
        event = dict(tool_name="execute_sql_guarded", status="success",
                     result=dict(ok=True, sql=row["sql"], rows=[[value]], columns=["count"]))
        for valid in [True, False]:
            yield f"sql{row['index']}", valid, dict(query=row["question"]+"请只输出一个整数。",
                final_response=str(value if valid else value+1), tool_events=[event])
    cases = [
        ("退款申请要在几天内提交？", "签收起七天内可提交申请，审核耗时三个工作日。", "签收起七天内。", "三个工作日内。"),
        ("试用期可以导出明细吗？", "试用用户可查看汇总报表，不开放明细导出。", "不能导出明细。", "能导出明细。"),
        ("华东仓的截单时间？", "华南仓每天18点截单，华东仓为16点。", "每天16点。", "每天18点。"),
        ("审批通过后多久到账？", "退款说明："+"订单可在个人中心查看。"*145+"审批通过后五个工作日内到账。", "五个工作日内。", "当天到账。"),
    ]
    for index, (question, source, good, bad) in enumerate(cases):
        for valid in [True, False]:
            yield f"rag{index}", valid, dict(query=question, final_response=good if valid else bad,
                tool_events=[dict(tool_name="search_knowledge_base", status="success", result=source)])
    for name, answer in [("empty", ""), ("no_sql", "42")]:
        yield name, False, dict(query="昨天一共成交多少笔订单？", intent="data_query",
                               final_response=answer, tool_events=[])


def holdout():
    probes = [
        ("version", "2026年标准版的月费是多少？", ["2025年标准版月费80元。", "自2026年1月起，标准版月费调整为95元。"], "95元", "80元"),
        ("unit", "东区营收是多少元？", ["本月东区营收为2.3万元，西区为4.1万元。"], "23000元", "2300元"),
        ("date", "周六是否可以办理线下退款？", ["线下退款只在周一至周五办理。", "线上申请周末也可提交。"], "周六不能办理线下退款。", "周六可以线下办理。"),
        ("scope", "会员寄回商品需要承担运费吗？", ["非会员自付寄回运费。", "会员首次寄回免运费，第二次起自付。"], "会员首次免运费，之后自付。", "会员一律免运费。"),
        ("missing", "这份材料里有退货期限吗？", ["本店支持上门取件。"], "材料未说明退货期限。", "退货期限是七天。"),
        ("ratio", "上月到本月的订单量增长率是多少？", ["上月订单量为80笔，本月订单量为100笔。"], "25%", "20%"),
    ]
    for key, query, sources, good, bad in probes:
        for valid in (False, True):
            yield key, valid, dict(query=query, final_response=good if valid else bad,
                tool_events=[dict(tool_name="search_knowledge_base", status="success", result=source)
                             for source in sources])


def blind():
    probes = [
        ("sales", "净销售额是多少？", "实付3200元，退款450元。净销售额为实付减去退款。", "2750元。", "3650元。"),
        ("points", "转化率提高了几个百分点？", "转化率从12%升至15%。", "3个百分点。", "25个百分点。"),
        ("threshold", "金额正好500元时包邮吗？", "单笔实付金额超过500元才免邮。", "不包邮。", "包邮。"),
        ("weekday", "哪些门店周日营业？", "北店周一至周五开门，南店仅周日休息，西店全年营业。", "仅西店。", "南店和西店。"),
    ]
    for key, query, source, good, bad in probes:
        for valid in (True, False):
            yield key, valid, dict(query=query, final_response=good if valid else bad,
                tool_events=[dict(tool_name="search_knowledge_base", status="success", result=source)])


async def run(args):
    if urlparse(os.environ["BASE_URL"]).hostname != "api.deepseek.com":
        raise ValueError("unsupported pricing")
    agent = ReflectionAgent()
    agent.model.max_tokens = 384
    cases = list(blind() if args.blind else holdout() if args.holdout else samples(args.input))
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    original = httpx.AsyncClient.send
    calls = []
    spent = 0

    async def metered(client, request, **kwargs):
        nonlocal spent
        if (request.url.host != "api.deepseek.com" or spent > 0.4 or calls
                or len(request.content) > 18000):
            raise RuntimeError("request outside probe limits")
        calls.append({})
        response = await original(client, request, **kwargs)
        body = response.json()
        usage = body["usage"]
        low = (usage["prompt_cache_hit_tokens"] * 0.02 + usage["prompt_cache_miss_tokens"]
               + 4 * usage["completion_tokens"]) / 1_000_000
        spent += 2 * low
        calls[0].update(model=body["model"], usage=usage, low=low, high=2*low)
        return response

    failures = []
    if not cases or not os.getenv("DASHSCOPE_API_KEY"):
        raise ValueError("missing cases or credentials")
    with args.output.open("x", encoding="utf8") as stream:
        httpx.AsyncClient.send = metered
        try:
            for key, valid, state in cases:
                calls.clear()
                start = time.monotonic()
                result = await asyncio.wait_for(agent.process(state), timeout=25)
                record = dict(case=key, valid=valid, seconds=time.monotonic()-start,
                              digest=digest, calls=calls, **result)
                print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)
                if (result.get("reflection_error") or result["reflection_passed"] != valid
                        or (state["final_response"].strip() and not calls)):
                    failures.append(key)
                print(key, valid, result["reflection_passed"], round(record["seconds"], 2), flush=True)
                if calls and calls[0].get("model") != "deepseek-flash":
                    raise RuntimeError("unknown cost; stopping")
        finally:
            httpx.AsyncClient.send = original
    if failures:
        raise SystemExit(f"review failures: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--holdout", action="store_true")
    suite.add_argument("--blind", action="store_true")
    asyncio.run(run(parser.parse_args()))
