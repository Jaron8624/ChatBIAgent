"""Conservative task structure routing; business nouns are not task counts."""
import re
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class TaskPlan:
    steps: tuple[str, ...]
    dependency: str
    sources: tuple[str, ...]

    def to_dict(self):
        return asdict(self)


def describe_task(query):
    query = str(query or "").strip()
    parts = tuple(part.strip(" ，,。") for part in re.split(
        r"(?:然后|再帮我|再帮|接着|之后|顺便|同时|另外|再(?=查|看|算|分析|对比))", query) if part.strip(" ，,。"))
    # Split only when both clauses express an actual request. A connector in
    # a noun phrase or descriptive text does not justify another model loop.
    request = re.compile(r"查|看|统计|计算|分析|对比|比较|汇总|解释|列出|告诉")
    steps = parts if len(parts) > 1 and all(request.search(part) for part in parts) else (query,)
    # "分别查 A 总数和 B 总数" shares one verb; the conjunction joins two
    # complete aggregate requests. Keep any trailing filter on the full query.
    count = r"(?:订单|评价)(?:总数|数量|量|数)"
    paired = re.search(rf"分别(?:查询|统计|计算|查)(?:一下)?\s*(?:(Olist)\s*(?:的)?)?\s*({count})\s*[和与及]\s*({count})\s*(?:[。！？!？]?$|[，,]\s*(?:用(?:两|2)行列出各自的数字|分别列出(?:各自的)?(?:数字|结果))[。！]?$)", query, re.I)
    if paired:
        dataset = f" {paired[1]} " if paired[1] else ""
        steps = tuple(f"统计{dataset}{metric}" for metric in paired.groups()[1:])
    sequential = bool(re.search(r"然后|接着|之后|根据(?:上面|该|这个|查询|结果)|再(?=查|看|算)", query))
    sources = []
    if re.search(r"知识库|内部文档|内部规定", query):
        sources.append("knowledge")
    if re.search(r"销量|订单|客户|商品|收入|利润|退款|支付", query):
        sources.append("data")
    if re.search(r"表结构|字段含义|schema|SQL写法", query, re.I):
        sources.append("schema")
    if re.search(r"我的偏好|我的历史|上次的结果", query):
        sources.append("memory")
    return TaskPlan(steps, "sequential" if len(steps) > 1 and sequential else "independent", tuple(sources))


def requires_loop(query):
    plan = describe_task(query)
    return len(plan.steps) > 1


def plan_only(query):
    """A ban on refunds/writes does not ban the requested read-only analysis."""
    clauses = re.split(r'[，,。；;\n]', str(query or ''))
    for clause in clauses:
        clause = clause.strip()
        if re.search(r'^(?:请)?(?:只(?:要|需|做|生成|提供|给出)|仅(?:需|要|生成|提供|给出)?).{0,20}(?:计划|方案|步骤)', clause):
            return True
        if re.fullmatch(r'(?:请)?(?:先|暂时)?(?:不要|暂不|无需|不必)(?:实际)?(?:执行|运行|查询)(?:任何操作|任何任务|任何SQL|SQL|查询|数据库)?[！! ]*', clause, re.I):
            return True
    return False
