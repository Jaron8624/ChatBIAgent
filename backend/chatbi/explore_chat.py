"""Compile a conversation into a bounded, read-only Olist analysis."""

import json
import os
import re
from datetime import date

from chatbi.studio import METRICS as SHARED_METRICS, ORDERS, REGISTRY, read
from chatbi.calendar_assets import match_calendar, sales_clarification
from governance.context import current
from harness.models import content_hash
from infra.llm_provider import create_chat_model

ONTOLOGY = json.loads(REGISTRY.with_name("commerce_ontology.json").read_text(encoding="utf8"))
METRICS = dict(SHARED_METRICS, paid=ONTOLOGY["payment_metric"])
DIMS = ONTOLOGY["dimensions"]
MEASURES = ONTOLOGY["metrics"]
VERSION = content_hash([ONTOLOGY, METRICS])
NUM = "零一二三四五六七八九十"


class Clarify(ValueError):
    pass


def number(s):
    return int(s) if s.isascii() else NUM.index(s)


def matches(q, labels):
    hits = [(m.start(), k) for k, pattern in labels.items() if (m := re.search(pattern, q, re.I))]
    return [k for _, k in sorted(hits)]


def is_followup(q):
    return re.match(
        r"我想看看排在|沿用|刚才的|只算|仅看|只看|再按|那|换成|改成|改为|继续|展开|下钻|上面|其中|按|取消筛选|去掉|再看|保留|加上",
        q,
    )


def related(q, previous):
    ctx = current()
    if ctx and (ctx.domain != "default" or ctx.project):
        # Project and custom domain definitions take priority over sample Olist semantics.
        return False
    if match_calendar(q) or sales_clarification(q):
        return False
    if re.search(
        r"发票|音乐|Chinook|Northwind|财年|自然周|执行SQL|删除|更新表|运行已审核|知识库", q, re.I
    ):
        return False
    if re.search(r"怎么算|怎么计算|什么口径|如何统计|统计口径", q) and matches(q, MEASURES):
        return True
    if previous and is_followup(q):
        return True
    return bool(
        re.search(r"20\d\d年", q)
        and re.search(
            r"客户州|买家州|收货州|州|城市|支付方式|付款方式|支付渠道|商家|卖家|品类|类目|类别|订单状态|编号|各状态|买家|商品ID|客户ID|维度",
            q,
        )
        and re.search(
            r"订单|运费|销售额|件数|销量|下单|商品金额|物流费|多少单|几单|成交|卖了|进账|件数|实付金额|付款金额|支付金额",
            q,
        )
    )


async def propose(q):
    # The model proposes supported concepts only. It cannot choose tables or SQL.
    prompt = (
        "提取本句明确要求的分组维度和统计指标。仅输出JSON，格式"
        '{"groups":[],"metrics":[]}。筛选条件不算分组。维度选自'
        + str({k: v[2].split("|")[0] for k, v in DIMS.items()})
        + "。指标选自"
        + str({k: METRICS[k][0] for k in MEASURES})
    )
    client = create_chat_model(
        model_name=os.getenv("AGENT_BASE_MODEL", "qwen-plus"), temperature=0, max_tokens=128
    )
    msg = await client.ainvoke([("system", prompt), ("human", q)])
    try:
        value = json.loads(str(msg.content).strip().removeprefix("\x60\x60\x60json").strip("\x60 \n"))
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def window(q, old):
    years = re.findall(r"(20\d\d)年", q)
    months = [number(x) for x in re.findall(r"(\d{1,2}|[一二三四五六七八九十])月", q)]
    quarter = re.search(r"第?([一二三四1-4])季度", q)
    if (
        len(years) > 1
        or len(months) > 2
        or any(not 1 <= m <= 12 for m in months)
        or (quarter and months)
    ):
        raise Clarify("请指定同一年内的月份、季度或两个月份的对比。")
    if re.search(
        r"20\d\d\s*(?:至|到|[-~])\s*20\d\d|20\d\d-\d{1,2}|[一二三四五六七八九十]十?[一二三四五六七八九十]月",
        q,
    ):
        raise Clarify("请使用单个年份和数字月份，例如 2025 年 11 月。")
    if not years and not months and not quarter and old:
        return old["window"]
    year = int(years[0]) if years else (int(old["window"][0][:4]) if old else None)
    if not year or re.search(
        r"\d+[日号]|上半年|下半年|最近|去年|今年|上月|本月|上季度|上周|本周|周末", q
    ):
        raise Clarify("请提供下单年份和具体月份或季度。")
    if quarter:
        first = 3 * number(quarter[1]) - 2
        last = first + 2
    else:
        first, last = (months[0], months[-1]) if months else (1, 12)
    if first > last:
        raise Clarify("请按时间先后填写两个月份。")
    start = date(year, first, 1).isoformat()
    end = date(year + int(last == 12), last % 12 + 1, 1).isoformat()
    compare = re.search("对比|比较|变化|差额|相差", q)
    if compare and (len(months) != 2 or first == last):
        raise Clarify("要比较哪两个月？请给出同一年中的两个不同月份。")
    if len(months) == 2 and not compare and not re.search(r"月\s*(?:至|到|-)", q):
        raise Clarify("要比较两个月，还是统计这段时间的合计？")
    return [start, end, date(year, last, 1).isoformat() if compare else ""]


def plan(q, old=None, hint=None):
    q = re.sub(r"(?<=\d)\s+(?=[年月])", "", q)
    old = old or {}
    if re.search("怎么算|怎么计算|什么口径|如何统计|统计口径", q):
        keys = matches(q, MEASURES) or old.get("metrics", [])
        if keys:
            definitions = [f"**{METRICS[k][0]}**  {METRICS[k][1]}。" for k in keys]
            if "paid" in keys:
                definitions.append(
                    "一笔订单可能含多个品类，也可能分多次付款。没有分摊规则，不能按商品品类或商家拆分实付金额。可以按支付方式或客户州查看。"
                )
            raise Clarify("\n\n".join(definitions))
    q = re.sub(r"排在第([一二三四五六七八九十]|\d+)的", r"第\1名的", q)
    average = re.search("平均每单商品金额|平均每单商品销售额|商品客单价", q)
    share = re.search("占比|占全部销售额的比例|销售额比例", q)
    if average:
        q = q.replace(average[0], "商品销售额")
    if share:
        q = q.replace(share[0], "")
    if re.search(
        r"排除|不含|除外|不是|未送达|同比|环比|占比|平均|客单价|退款|增长率|中位|利润|大于|小于|超过|至少|[<>;]|去年|今年|上月|上季度|最近|上半年|下半年|周末|\d+[日号]",
        q,
    ):
        raise Clarify("这个条件还不能安全组合。请分开指定下单时间、分组和统计指标。")
    rank_group = re.search(r"(?:每个|每组|各取|分别取)", q)
    rank_size = re.search(r"(?:最高|最低|各取前|分别取前|前)(?:的)?(\d+|[一二三四五六七八九十两])", q)
    if rank_group and not rank_size:
        raise Clarify("请指定每组按什么指标取前几名。")
    filters = dict(old.get("filters", {}))
    pick = re.search(r"(?:只看|仅看|下钻到|那|上面|其中)?第(\d+|[一二三四五六七八九十])名", q)
    if pick:
        idx = number(pick[1]) - 1
        if (
            len(old.get("groups", [])) != 1
            or not old.get("order")
            or not 0 <= idx < len(old.get("values", []))
        ):
            raise Clarify("请先按一个维度排名，再选取已显示的名次。")
        filters[old["groups"][0]] = old["values"][idx]
    if "取消筛选" in q or "全部状态" in q:
        if "取消筛选" in q:
            filters.clear()
        else:
            filters.pop("status", None)
    statuses = {v for k, v in ONTOLOGY["statuses"].items() if k in q}
    if len(statuses) > 1:
        raise Clarify("请指定一个状态，或按订单状态分组。")
    if statuses:
        filters["status"] = statuses.pop()
    if len(re.findall(r"\d{4}年", q)) > 1 or re.search(
        r"不包括|除去|以外|未发货|未签收|未取消|未支付|非已|排在|不足|不低于|低于|高于|多于|少于|大于|[≠≥≤]|同比|环比|比率|比例|退货|毛利|折扣|成本|净额|自然周|按周|小时",
        q,
    ):
        raise Clarify("有不能确定的时间、筛选或计算条件，请拆开提问。")
    group_text = q
    for key, (_, _, pattern) in DIMS.items():
        # Explicit drill values use a small literal alphabet. No SQL fragments.
        m = re.search(
            r"(?:" + pattern + r")\s*(?:为|是|=|：)\s*([A-Za-z0-9_ -]{1,64})(?![A-Za-z0-9_ -])", q
        )
        if m:
            filters[key] = m[1].strip()
            group_text = group_text.replace(m[0], "")
    states = re.findall(r"(?<![a-zA-Z])([a-zA-Z]{2})州", q)
    if states:
        axes = [k for k in old.get("groups", []) if k.endswith("_state")]
        if len(states) != 1 or len(axes) != 1:
            raise Clarify("请指定客户州或商家州，例如客户州为 RJ。")
        filters[axes[0]] = states[0].upper()
        group_text = group_text.replace(states[0] + "州", "")
    if re.search(r"(?:城市|州|商品品类|类目|类别|方式|编号|ID|状态)\s*(?:为|是|=|：)", group_text):
        raise Clarify("筛选值无法识别，请使用数据中的原始名称或编码。")
    if len(old.get("groups", [])) == 1:
        parent = old["groups"][0]
        for word, key in ONTOLOGY["hierarchies"].get(parent, {}).items():
            # Only resolve a bare child label within the previously chosen business role.
            group_text = re.sub(
                r"(按|下钻到)" + word + r"(?=再|细分|分组|统计|看|展开|$)",
                lambda m: m[1] + DIMS[key][2].split("|")[0],
                group_text,
            )
    groups = matches(group_text, {k: v[2] for k, v in DIMS.items()})
    metrics = matches(q, MEASURES)
    # For colloquial expressions require agreement between the model and a unit
    # present in the user's own words. Never accept inferred filters or SQL.
    inferred = (hint or {}).get("metrics")
    unit = next(
        (
            key
            for key, pattern in (
                ("orders", "几单|多少笔|几笔"),
                ("items", "多少件|几件"),
                ("sales", "货值|商品总价"),
            )
            if re.search(pattern, q)
        ),
        None,
    )
    if not metrics and unit and inferred == [unit]:
        metrics = [unit]
    if not metrics and re.search("卖了|几单|成交|进账", q):
        raise Clarify("这里想看订单量、商品件数、商品销售额还是实际付款金额？")
    if "城市" in group_text and not any(k.endswith("_city") for k in groups):
        raise Clarify("这里的城市指客户城市还是商家城市？")
    if "州" in group_text and not any(k.endswith("_state") for k in groups):
        raise Clarify("这里的州指客户州还是商家州？")
    if re.search("只看|仅看|筛选|限定", q) and not (
        pick or states or statuses or group_text != q or "取消筛选" in q or "季度" in q or "月" in q
    ):
        raise Clarify("请用维度名和取值筛选，例如商品品类为 toys。")
    if re.search("去掉|取消排名", q):
        raise Clarify("要保留哪些筛选条件？请重新列出。")
    if "加上" in q or "保留原" in q:
        groups = list(dict.fromkeys(old.get("groups", []) + groups))
        metrics = list(dict.fromkeys(old.get("metrics", []) + metrics))
    if (
        old
        and not groups
        and not metrics
        and not pick
        and not statuses
        and filters == old.get("filters")
        and not re.search(r"年|月|季度|取消筛选|前[一二三四五六七八九十0-9]|降序|升序", q)
    ):
        raise Clarify("没有识别到新的条件。请说明要看的指标、维度或筛选值。")
    if not groups and re.search("按.+分组|下钻到", group_text):
        raise Clarify("请指定已登记的分组，比如客户城市、商品品类或商家州。")
    groups = groups or list(old.get("groups", []))
    metrics = metrics or list(old.get("metrics", []))
    if not groups or not metrics or len(groups) > 4:
        raise Clarify("请说明分组维度和指标，例如按客户州看订单量。一次最多四个维度。")
    # Preserve the requested column order even if the model reorders the fields.
    accepted = []
    for key, values in (("groups", groups), ("metrics", metrics)):
        candidate = (hint or {}).get(key)
        if isinstance(candidate, list) and candidate == values:
            accepted.append(key)
    top = re.search(r"(?:前|后|TOP\s*)(\d+|[零一二三四五六七八九十]+)", q, re.I)
    if top and (not top[1].isascii() and len(top[1]) > 1 or not 1 <= number(top[1]) <= 100):
        raise Clarify("排名请使用 1 到 100 的数字。")
    sort = matches(q.split("按")[-1], MEASURES)
    ranking = bool(top or re.search(r"从高到低|从低到高|降序|升序", q))
    size = number(top[1]) if top else None
    if pick and not ranking and metrics == old.get("metrics") and old.get("limit"):
        ranking = True
        sort = [old["order"]]
        size = old["limit"]
    if rank_group:
        if len(groups) != 2 or len(metrics) != 1:
            raise Clarify("组内排名请指定两个维度和一个指标。")
        size = number(rank_size[1].replace("两", "二"))
        if not 1 <= size <= 100:
            raise Clarify("请将组内名次限制在 1 到 100。")
        ranking = True
    if old and "其他条件不变" in q and not ranking:
        ranking = bool(old.get("order"))
        size = old.get("limit")
        sort = [old["order"]] if ranking else []
        if ranking and sort[0] not in metrics:
            raise Clarify("指标已变更，请重新指定排序方式。")
    if not ranking and re.search("最高|最低|最多|最少|第一名", q) and not pick:
        size = 1
        ranking = True
    periods = window(q, old)
    if periods[2] and ("month" in groups or "day" in groups):
        raise Clarify("月份对比请按非日期维度分组。")
    calculation = (
        "average"
        if average
        else "share" if share else old.get("calculation") if "其他条件不变" in q else None
    )
    if calculation and (metrics != ["sales"] or periods[2] or rank_group or (share and average)):
        raise Clarify("请单独查看商品销售额占比或每单商品金额。")
    return dict(
        calculation=calculation,
        version=VERSION,
        groups=groups,
        metrics=metrics,
        filters=filters,
        window=periods,
        limit=size,
        partition=bool(rank_group),
        order=(sort[-1] if sort else metrics[0]) if ranking else None,
        asc=(
            old.get("asc", False)
            if "其他条件不变" in q
            else bool(re.search("从低到高|升序|最低|最少|后[一二三四五六七八九十0-9]", q))
        ),
        model_fields=accepted,
    )


def compile_plan(p):
    start, end, other = p["window"]
    ts = "order_purchase_timestamp"
    fields = [DIMS[k][1] for k in p["groups"]]
    labels = [DIMS[k][2].split("|")[0] for k in p["groups"]]
    needed = {DIMS[k][0] for k in [*p["groups"], *p["filters"]]}
    where = [f"{ts} >= '{date.fromisoformat(start)}'", f"{ts} < '{date.fromisoformat(end)}'"]
    for key, value in p["filters"].items():
        if not re.fullmatch("[A-Za-z0-9_ -]{1,64}", value):
            raise Clarify("筛选值格式不支持。")
        where.append(f"{DIMS[key][1]} = '{value}'")
    for k in p["metrics"]:
        if k not in MEASURES:
            raise Clarify("未知指标。")
        name, _, expr, tables = METRICS[k]
        if len(tables) > 1:
            needed.add("payment" if k == "paid" else "item")
        if not other:
            if p.get("calculation") == "average":
                fields.append("1.0 * SUM(price) / NULLIF(COUNT(DISTINCT order_id),0)")
                labels.append("每单商品金额")
            else:
                fields.append(expr)
                labels.append(name)
            if p.get("calculation") == "share":
                fields.append("100.0 * SUM(price) / NULLIF(SUM(SUM(price)) OVER (),0)")
                labels.append("销售额占比 (%)")
            continue

        def conditional(day):
            test = f"strftime('%Y-%m',{ts}) = '{date.fromisoformat(day).isoformat()[:7]}'"
            if k == "orders":
                return f"COUNT(DISTINCT CASE WHEN {test} THEN order_id END)"
            col = {"items": "1", "sales": "price", "freight": "freight_value", "paid": "payment_value"}[
                k
            ]
            return f"SUM(CASE WHEN {test} THEN {col} ELSE 0 END)"

        a, b = conditional(start), conditional(other)
        fields.extend([a, b, f"{b} - {a}"])
        labels.extend([start[:7] + name, other[:7] + name, "变化量"])
    if other:
        where.append(f"strftime('%Y-%m',{ts}) IN ('{start[:7]}','{other[:7]}')")
    source = ORDERS
    relations = ONTOLOGY["relations"]
    for key in list(needed):
        while key != "orders":
            key = relations[key][0]
            needed.add(key)
    if sum(relations[k][3] == "one:many" for k in needed if k != "orders") > 1:
        raise Clarify(
            "一笔订单可以有多条支付记录和多个商品。请分开查询实付金额和商品明细，避免重复计入。"
        )
    for key, (_, table, column, _) in relations.items():
        if key in needed:
            source += f" JOIN {table} USING({column})"
    n = len(p["groups"])
    indexes = ", ".join(str(i + 1) for i in range(n))
    order = indexes
    if p["order"]:
        col = n + (p["metrics"].index(p["order"]) + 1) * (3 if other else 1)
        order = f"{col} {'ASC' if p['asc'] else 'DESC'}, {indexes}"
    limit = p["limit"] or 101
    sql = f"SELECT {', '.join(fields)} FROM {source} WHERE {' AND '.join(where)} GROUP BY {indexes} ORDER BY {order} LIMIT {limit}"
    if p["partition"]:
        if other:
            raise Clarify("暂不支持按月度变化做组内排名。")
        direction = "ASC" if p["asc"] else "DESC"
        sql = (
            f"SELECT ranked.parent_key, ranked.child_key, ranked.amount FROM ("
            f"SELECT {fields[0]} AS parent_key, {fields[1]} AS child_key, {fields[2]} AS amount, "
            f"ROW_NUMBER() OVER (PARTITION BY {fields[0]} ORDER BY {fields[2]} {direction}, {fields[1]}) AS position "
            f"FROM {source} WHERE {' AND '.join(where)} GROUP BY 1, 2) AS ranked "
            f"WHERE ranked.position <= {limit} ORDER BY ranked.parent_key, ranked.position LIMIT 101"
        )
    return sql, labels


def execute(p):
    sql, labels = compile_plan(p)
    rows = read(sql)
    if len(rows) > 100:
        raise Clarify("结果超过 100 组，请缩小时间范围或指定排名数量。")
    start, end, other = p["window"]
    period = (
        f"{start[:7]} 与 {other[:7]}，变化量按后月减前月" if other else f"{start} 至 {end}（不含结束日）"
    )
    filters = [DIMS[k][2].split("|")[0] + " = " + v for k, v in p["filters"].items()]
    lines = ["**下单时间** " + "，".join([period, *filters])]

    def row(values):
        return (
            "| "
            + " | ".join(
                (f"{x:.2f}" if isinstance(x, float) else str(x)).replace("|", r"\|").replace("\n", " ")
                for x in values
            )
            + " |"
        )

    if p["order"]:
        label = METRICS[p["order"]][0] if not other else "变化量"
        if p.get("calculation") == "average":
            label = "每单商品金额"
        detail = "各组内" if p["partition"] else ""
        detail += "按" + label + ("升序" if p["asc"] else "降序")
        if p["limit"]:
            detail += f"，取前 {p['limit']} 名"
        lines.append(detail + "。")
    if rows:
        lines += ["", row(labels), row(["---"] * len(labels)), *map(row, rows)]
    else:
        lines += ["", "这组条件下没有匹配记录。"]
    lines += ["", "。".join(METRICS[k][1] for k in p["metrics"]) + "。"]
    if p.get("calculation") == "average":
        lines.append("每单商品金额等于组内商品金额合计除以组内去重订单数。")
    if p.get("calculation") == "share":
        lines.append("分母是筛选后所有组的商品销售额合计，在取前几名之前计算。")
    if "orders" in p["metrics"] and "olist_order_items_dataset" in sql:
        lines.append("仅统计有匹配商品明细的订单。同一订单可能出现在多个组，不能直接累加各组订单量。")
    return "\n".join(lines), sql, rows, labels
