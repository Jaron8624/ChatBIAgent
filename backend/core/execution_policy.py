"""Conservative per-request performance choices; never bypass access or SQL guards."""
import json
import math
import os
import re
from decimal import Decimal, InvalidOperation


def enabled(name):
    return os.getenv(name, 'true').lower() in {'1', 'true', 'yes'}


def scalar_count_request(query):
    """Only a closed grammar, not a broad substring classifier, may skip models."""
    q=re.sub(r'[\s，,。？！?!、]', '', str(query or ''))
    q=re.sub(r'请(?:简短|简洁)回答', '', q)
    q=re.sub(r'^那|呢$', '', q)
    return bool(re.fullmatch(
        r'(?:统计|查询|查看|计算)?(?:Olist的?)?订单(?:总数|数量|量)(?:只看(?:delivered|canceled|shipped|approved)状态)?'
        r'|(?:统计|查询|查看|计算)?(?:Olist的?)?(?:delivered|canceled|shipped|approved)(?:状态)?的?订单(?:总数|数量|量)', q, re.I))


def verified_count_answer(query, routed, guarded):
    ir=routed.get('ir', {})
    if not scalar_count_request(query) or not routed.get('compiled'):
        return None
    if ir.get('metrics')!=['order_count'] or ir.get('dimensions') or ir.get('composite'):
        return None
    if not guarded.ok or guarded.warnings or guarded.repaired or len(guarded.rows)!=1 or len(guarded.columns)!=1:
        return None
    row=guarded.rows[0]
    if len(row)!=1 or isinstance(row[0],bool) or not isinstance(row[0],(int,float)):
        return None
    value=row[0]
    if not math.isfinite(value) or value<0 or value!=int(value):
        return None
    status=ir.get('filters',{}).get('order_status')
    mentioned=re.findall(r'\b(delivered|canceled|shipped|approved)\b',query,re.I)
    if mentioned and (len(set(s.lower() for s in mentioned))!=1 or status!=mentioned[0].lower()):
        return None
    # Do not silently render filters not covered by this response template.
    if set(ir.get('filters',{}))-{'order_status'} or isinstance(status,list):
        return None
    qualifier=f'，状态为 {status}' if status else ''
    return f'Olist 订单总数为 {int(value)} 笔{qualifier}。'


def review_before_publish(query):
    return enabled('ORCHESTRATOR_SELECTIVE_REVIEW') and bool(re.search(
        r'退款|支付|转账|删除|个人信息|隐私|执行操作|修改订单', str(query or '')))


SQL_RESULT_TOOLS = frozenset({"execute_sql", "execute_sql_guarded"})


def successful_sql(event):
    name = event.get("tool_name") or event.get("tool")
    if name not in SQL_RESULT_TOOLS or event.get("status") != "success":
        return None
    value = event.get("result")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if (isinstance(value, dict) and not value.get("error") and value.get("ok") is not False
            and (name != "execute_sql_guarded" or value.get("ok") is True)
            and isinstance(value.get("columns"), list) and value["columns"]
            and isinstance(value.get("rows"), list)
            and all(isinstance(row, (list, tuple)) and len(row) == len(value["columns"])
                    for row in value["rows"])):
        return value
    return None


def rendered_counts(results):
    """Render supported count shapes directly from guarded result rows."""
    labels = {"order_count": "订单数", "review_count": "评价数",
              "artist_count": "艺人数", "track_count": "曲目数"}
    if not results or any(not r or r.get("warnings") or r.get("repaired") for r in results):
        return None
    if len(results) == 1 and results[0]["columns"] == ["order_status", "order_count"]:
        rows = results[0]["rows"]
        if not rows or len(rows) != results[0].get("row_count", len(rows)):
            return None
        return "| 订单状态 | 订单数 |\n| --- | ---: |\n" + "\n".join(
            f"| {str(status).replace('|', '')} | {count} |" for status, count in rows)
    details = []
    for result in results:
        keys, values = result["columns"], result["rows"]
        if len(keys) != 1 or keys[0] not in labels or len(values) != 1 or len(values[0]) != 1:
            return None
        value = values[0][0]
        if type(value) is not int or value < 0 or keys[0] in [k for k, _ in details]:
            return None
        details.append((keys[0], value))
    return "\n".join(f"{labels[key]}：{value:,}" for key, value in details)


def rendered_category_revenue(query, guarded, limit):
    if (re.search(r"图|趋势|分析|占比|环比|同比|对比|解读|变化|预测|原因|建议", query)
            or guarded.columns != ["product_category_name", "sales_revenue"]
            or not guarded.rows or len(guarded.rows) > 50 or guarded.repaired):
        return None
    try:
        pairs = [(str(label).replace("|", "").replace("\n", " "), Decimal(str(value)))
                 for label, value in guarded.rows]
        if any(not value.is_finite() for _, value in pairs):
            return None
    except (InvalidOperation, ValueError):
        return None
    header = "各品类销售额（BRL）"
    if limit is None:
        header += f"，合计 {sum(value for _, value in pairs):,.2f} BRL"
    return header + "\n\n| 品类 | 销售额（BRL） |\n| --- | ---: |\n" + "\n".join(
        f"| {label} | {value:,.2f} |" for label, value in pairs)
