"""Versioned Olist question templates. No user-supplied SQL or guessed dates."""
import math
import re
from datetime import date, timedelta

from governance.context import current


PATTERN = re.compile(
    r"(?:请)?(?:查询|统计|查看|计算)?(?:Olist的?)?(?P<year>20[0-9]{2})"
    r"(?:(?:年)?(?:至|到|[-~])(?P<end>20[0-9]{2})年|年"
    r"(?:(?P<month>0?[1-9]|1[0-2])月|第?(?P<quarter>[一二三四1-4])季度)?)"
    r"的?(?P<group>按月统计|每月|各月|各订单状态|按订单状态统计)?"
    r"(?:(?P<status>已取消|已送达|delivered|canceled)的?)?"
    r"(?P<metric>订单量|订单数|订单总数|订单数量|销售额|商品销售额)"
    r"(?P<compare>同比|环比)?(?:是多少|多少|如何)?[？?。]?", re.I)
STATUS = {"已取消": "canceled", "已送达": "delivered"}


def month_start(index):
    year, month = divmod(index, 12)
    return date(year, month + 1, 1).isoformat()


def sales_clarification(query):
    """Do not silently substitute item price for settlement or refund facts."""
    ctx = current()
    if ctx and (ctx.domain != "default" or ctx.project):
        return None
    if re.fullmatch(r"(?:请)?(?:查询|统计|查看|计算)?(?:Olist的?)?(?:20[0-9]{2}年(?:[0-9]{1,2}月)?)?"
                    r"(?:净销售额|退款后销售额|实际到账销售额)(?:是多少|多少)?[？?。]?",
                    re.sub(r"\s+", "", query), re.I):
        return ("当前销售额按商品明细金额合计，不含运费，也没有扣除退款。"
                "你想先看商品销售额，还是提供退款或结算明细后再算净额？")
    return None


def match_calendar(query):
    ctx = current()
    if ctx and (ctx.domain != "default" or ctx.project):
        return None
    m = PATTERN.fullmatch(re.sub(r"\s+", "", query))
    if not m:
        return None
    year = int(m["year"])
    start, span = year * 12, 12
    if m["end"]:
        span *= int(m["end"]) - year + 1
    elif m["month"]:
        start += int(m["month"]) - 1
        span = 1
    elif m["quarter"]:
        q = m["quarter"].translate(str.maketrans("一二三四", "1234"))
        start += 3 * (int(q) - 1)
        span = 3
    group, compare = m["group"], m["compare"]
    if not 1 <= span <= 48 or (compare and (group or m["end"])):
        return None
    if compare == "环比" and span == 12:
        return None
    metric = "sales_revenue" if "销售额" in m["metric"] else "order_count"
    dimension = ("order_status" if "状态" in group else "year_month") if group else ""
    if dimension == "order_status" and (m["status"] or metric != "order_count"):
        return None
    filters = {"purchase_window": [month_start(start), month_start(start + span)]}
    if m["status"]:
        filters["order_status"] = STATUS.get(m["status"], m["status"].lower())
    shift = 12 if compare == "同比" else span
    return {"id": "olist.calendar.v1", "metric": metric, "dimension": dimension,
            "filters": filters, "compare": compare,
            "prior": [month_start(start - shift), month_start(start - shift + span)] if compare else None}


def compile_calendar(query, asset, compiler, include_bounds=False):
    from governance.policy import enforce_sql
    metric, dim = asset["metric"], asset["dimension"]
    plan = {"metrics": [metric], "dimensions": [dim] if dim else [],
            "filters": asset["filters"], "sort": {}, "limit": None}
    errors = compiler.validate_plan(plan)
    if errors:
        raise ValueError(str(errors))
    sql = compiler.compile(plan)
    coverage = ("SELECT DATE(MIN(order_purchase_timestamp)) AS first_order, "
                "DATE(MAX(order_purchase_timestamp)) AS last_order FROM olist_orders_dataset")
    if asset["prior"]:
        prior = {**plan, "filters": {**asset["filters"], "purchase_window": asset["prior"]}}
        sql = f"SELECT ({sql}) AS {metric}, ({compiler.compile(prior)}) AS previous_value"
        if include_bounds:
            sql += f", bounds.* FROM ({coverage}) AS bounds"
        plan["comparison"] = prior
    else:
        if include_bounds:
            sql = f"SELECT facts.*, bounds.* FROM ({sql}) AS facts CROSS JOIN ({coverage}) AS bounds"
        if dim:
            sql += " ORDER BY 1 ASC"
    enforce_sql(sql)
    tables = ["olist_orders_dataset"]
    if metric == "sales_revenue":
        tables.append("olist_order_items_dataset")
    ir = {**plan, "query": query, "tables": tables, "domains": ["olist"],
          "route": "semantic_compile", "reasons": [asset["id"]], "confidence": 1.0}
    return {"compiled": True, "asset": asset, "ir": ir, "sql": sql, "metric_plan": plan}


def render_calendar(routed, result):
    a = routed["asset"]
    if not result.ok or result.repaired or result.sql != routed["sql"]:
        return None
    metric, dim, comp = a["metric"], a["dimension"], a["compare"]
    expected = ([dim] if dim else []) + [metric] + (["previous_value"] if comp else []) + ["first_order", "last_order"]
    if result.columns != expected or any(len(r) != len(expected) for r in result.rows):
        return None
    count = metric == "order_count"
    label = "订单量" if count else "销售额"
    basis = "按订单号去重" if count else "按商品明细金额求和，不含运费"
    def fmt(v):
        return f"{v:,}" if count else f"{v:,.2f}"
    def window(w):
        return f"{w[0]} 至 {w[1]}（不含结束日）"
    scope = f"Olist · 按下单时间 {window(a['filters']['purchase_window'])} · {basis}"
    if status := a["filters"].get("order_status"):
        scope += f" · 仅 {status}"
    rows = [row[:-2] for row in result.rows]
    if not rows or (not dim and rows[0][0] is None):
        return f"没有可汇总的{label}记录。\n\n{scope}"
    first, last = result.rows[0][-2:]
    if not first or not last:
        return None
    start, end = a["filters"]["purchase_window"]
    last_day = date.fromisoformat(end) - timedelta(days=1)
    if first > (a["prior"][0] if comp else start) or last < last_day.isoformat():
        scope += f" · **数据范围提示** 库内下单日期仅从 {first} 到 {last}"
        if comp:
            return f"数据未覆盖完整对比期，暂不计算{comp}。\n\n{scope}"
    if comp and rows[0][1] is None:
        return f"缺少基期金额，暂不计算{comp}。\n\n{scope}"
    if result.warnings or len(rows) > 48:
        return None
    for row in rows:
        if dim and not re.fullmatch(r"[a-z_]+|[0-9]{4}-[0-9]{2}", str(row[0])):
            return None
        for v in row[int(bool(dim)):]:
            if type(v) not in (int, float) or not math.isfinite(v) or (count and type(v) != int):
                return None
    if dim:
        name = "下单月份" if dim == "year_month" else "订单状态"
        lines = [f"| {name} | {label} |", "| --- | ---: |"]
        lines.extend(f"| {k} | {fmt(v)} |" for k, v in rows)
        import json
        chart = {
            "tooltip": {"trigger": "axis", "renderMode": "richText"},
            "grid": {"containLabel": True},
            "xAxis": {"type": "category", "data": [row[0] for row in rows]},
            "yAxis": {"type": "value", "name": label},
            "series": [{"name": label, "type": "bar",
                        "data": [row[1] if count else round(row[1], 2) for row in rows]}],
        }
        text = "\n".join(lines) + f"\n\n{scope} · 仅列出有记录的分组"
        return text + "\n\n```chart\n" + json.dumps(chart, ensure_ascii=False) + "\n```"
    if len(rows) != 1:
        return None
    value = rows[0][0]
    answer = f"{label}为 **{fmt(value)}**。"
    if comp:
        prior = rows[0][1]
        change = f"{(value - prior) / prior:+.2%}" if prior else "基期为零，无法计算变化率"
        answer += f"{comp} {change}。基期 {window(a['prior'])}，{label}为 {fmt(prior)}。"
    return f"{answer}\n\n{scope}"
