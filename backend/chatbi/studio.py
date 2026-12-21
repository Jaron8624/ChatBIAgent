"""Read-only governed analytics. SQL expressions come only from the server."""
import json
import math
from collections import defaultdict
from datetime import date, timedelta, datetime, timezone
from difflib import SequenceMatcher

from sqlalchemy import select

from chatbi.sql_guard import SQLValidator
from governance.context import business_context
from governance.policy import enforce_sql
from governance.schema import records
from governance.service import GovernanceConflict
from harness.models import content_hash, utc_now
from tools.sql_executor import execute_sql

ORDERS = "olist_orders_dataset"
# Server-owned registry, deployed and reviewed together with code.
from pathlib import Path
REGISTRY = Path(__file__).resolve().parents[2] / "docs/knowledge/studio_metrics.json"
METRICS = json.loads(REGISTRY.read_text(encoding="utf8"))
VERSION = content_hash([METRICS, "studio.1"])
DAY = timedelta(days=1)


def period(d, grain, fiscal, week_start=1):
    if grain == "day":
        return d.isoformat()
    if grain in ("week", "business_week"):
        return (d - timedelta(days=(d.isoweekday()-week_start) % 7)).isoformat()
    if grain == "month":
        return d.strftime("%Y-%m")
    year = d.year - int(d.month < fiscal)
    key = f"FY{year}"
    return key if grain == "year" else key + f"-Q{(d.month - fiscal) % 12 // 3 + 1}"


def validate(spec):
    if not isinstance(spec, dict) or set(spec) - {"metric", "start", "end", "grain", "fiscal_start", "week_start"}:
        raise ValueError("unknown_spec_field")
    start, end = date.fromisoformat(spec["start"]), date.fromisoformat(spec["end"])
    fiscal = spec.get("fiscal_start", 1)
    if type(fiscal) is not int or not 1 <= fiscal <= 12 or not 1 <= (end-start).days <= 1461 or start.year < 2000:
        raise ValueError("invalid_window")
    if "week_start" in spec and (spec["grain"] != "business_week" or type(spec["week_start"]) is not int or not 1 <= spec["week_start"] <= 7):
        raise ValueError("invalid_business_week")
    if spec["grain"] not in ("day", "week", "business_week", "month", "quarter", "year") or spec["metric"] not in METRICS:
        raise ValueError("unknown_grain_or_metric")
    return start, end, fiscal


def read(sql):
    enforce_sql(sql)
    if SQLValidator().validate(sql):
        raise ValueError("studio_sql_rejected")
    result = json.loads(execute_sql(sql))
    if "error" in result:
        raise ValueError("source_unavailable_or_schema_changed")
    return result["rows"]


def query(spec, drill=None):
    start, end, fiscal = validate(spec)
    name, basis, expr, tables = METRICS[spec["metric"]]
    media = tables == ["chinook.Invoice"]
    timestamp = "InvoiceDate" if media else "order_purchase_timestamp"
    category = "BillingCountry" if media else "order_status"
    source = " JOIN ".join(tables) + (" USING(order_id)" if len(tables) > 1 else "")
    groups = defaultdict(list)
    for i in range((end-start).days):
        day = start + i*DAY
        groups[period(day, spec["grain"], fiscal, spec.get("week_start", 1))].append(day.isoformat())
    if drill is not None:
        if drill not in groups:
            raise ValueError("period_out_of_range")
        start = date.fromisoformat(groups[drill][0])
        end = date.fromisoformat(groups[drill][-1]) + DAY
    where = f"{timestamp} >= '{start}' AND {timestamp} < '{end}'"
    if drill is not None:
        raw = read(f"SELECT {category}, {expr} AS measure FROM {source} WHERE {where} GROUP BY {category} ORDER BY 2 DESC")
        total = sum(v for _, v in raw)
        return {"period": drill, "groups": [
            {"status": k, "value": round(v, 2), "share": round(v/total, 6) if total else None}
            for k, v in raw]}
    raw = read(f"SELECT DATE({timestamp}) AS day_key, {expr} AS measure FROM {source} WHERE {where} GROUP BY 1 ORDER BY 1")
    daily = dict(raw)
    if any(v is None or not math.isfinite(v) for v in daily.values()):
        raise ValueError("invalid_metric_value")
    rows, running, missing = [], 0, 0
    for key, days in groups.items():
        values = [daily[d] for d in days if d in daily]
        gaps = len(days)-len(values)
        missing += gaps
        value = round(sum(values), 2) if values else None
        running += sum(values)
        previous = rows[-1]["value"] if rows else None
        change = None
        partial = (period(date.fromisoformat(days[0])-DAY, spec["grain"], fiscal, spec.get("week_start", 1)) == key or
                   period(date.fromisoformat(days[-1])+DAY, spec["grain"], fiscal, spec.get("week_start", 1)) == key)
        complete = not partial and not gaps
        if complete and previous and rows[-1]["complete"]:
            change = round((value-previous)/previous, 6)
        moving = None
        if complete and len(rows) >= 2 and all(r["complete"] for r in rows[-2:]):
            moving = round((value+previous+rows[-2]["value"])/3, 2)
        rows.append(dict(period=key, value=value, missing_days=gaps, complete=complete,
                         cumulative=round(running, 2) if not missing else None,
                         change=change, moving3=moving))
    return dict(metric=name, basis=basis, tables=tables, revision=VERSION, rows=rows,
                missing_days=missing, last_observation=max(daily, default=None))


def operate(svc, ctx, op, body):
    if ctx.domain not in ("commerce", "media") or ctx.project or ctx.user_id <= 0:
        raise PermissionError("analytics_domain_required")
    if {"execute_sql", "execute_sql_guarded", "*"} & set(ctx.policy.get("denied_tools", [])):
        raise PermissionError("sql_disabled")
    with business_context(ctx):
        return dispatch(svc, ctx, op, body)


def dispatch(svc, ctx, op, b):
    tenant, dom, uid = ctx.tenant, ctx.domain, ctx.user_id
    def key(kind, value):
        return svc.key(tenant, dom, kind, value)

    def save(rid, kind, payload, version=0):
        return svc.put(rid, tenant, dom, kind, payload, version)

    if op == "inbox":
        with svc.engine.connect() as conn:
            rows = conn.execute(select(records).where(
                records.c.tenant == tenant, records.c.domain == dom,
                records.c.kind == "alert").order_by(records.c.updated_at.desc())).mappings()
            return [dict(id=r["id"], version=r["version"], **r["payload"]) for r in rows
                    if r["payload"]["uid"] == uid and not r["payload"].get("resolved")][:100]
    if op == "resolve":
        item = svc.get(b["id"], tenant, dom)
        if not item or item["kind"] != "alert" or item["payload"]["uid"] != uid:
            raise KeyError(b["id"])
        return save(item["id"], "alert", dict(item["payload"], resolved=utc_now()), b["version"])
    if op in ("cohort", "insights"):
        from chatbi.studio_insights import cohort, insights
        return cohort(b) if op == "cohort" else insights(b)
    if op == "query":
        return query(b)
    if op == "catalog":
        return [{"id": k, "name": v[0], "basis": v[1], "tables": v[3], "revision": VERSION}
                for k, v in METRICS.items() if set(v[3]) <= set(ctx.policy.get("allowed_tables", []))
                and set(v[3]) <= set(ctx.policy.get("data_projection", v[3]))]
    if op == "save":
        spec, title = b["spec"], b["title"]
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= 80:
            raise ValueError("invalid_title")
        title = title.strip()
        evidence = query(spec)
        if not evidence["last_observation"]:
            raise ValueError("empty_asset")
        return save(key("analysis", [uid, title, spec, utc_now()]), "analysis",
                    dict(spec=spec, title=title, author=uid, status="pending",
                         policy=ctx.policy_hash, revision=VERSION, created=utc_now(),
                         evidence=content_hash(evidence)))
    if op in ("search", "impact", "lookup"):
        text = str(b.get("text", ""))[:80].casefold()
        with svc.engine.connect() as conn:
            items = conn.execute(select(records).where(
                records.c.tenant == tenant, records.c.domain == dom,
                records.c.kind == "analysis").order_by(records.c.updated_at.desc())).mappings()
            found = []
            for row in items:
                a = row["payload"]
                if a["status"] == "active" and datetime.fromisoformat(a["expires_at"]) <= datetime.now(timezone.utc):
                    a = dict(a, status="expired")
                if a["status"] != "active" and uid != a["author"] and ctx.role != "owner":
                    continue
                if op == "impact" and a["spec"]["metric"] != b["metric"]:
                    continue
                if op == "lookup" and (a["status"] != "active" or a["title"] != b["title"]):
                    continue
                title = a["title"].casefold()
                score = 1 if text in title else SequenceMatcher(None, text, title).ratio()
                if score >= .5:
                    found.append(dict(id=row["id"], version=row["version"], score=score, **a))
        if op == "lookup":
            if not found:
                raise KeyError("no_verified_asset")
            if len(found) > 1:
                raise GovernanceConflict("ambiguous_asset_title")
            return dispatch(svc, ctx, "run", {"id":found[0]["id"]})
        if op == "impact":
            return found
        return sorted(found, key=lambda x: -x["score"])[:100]
    rid = b["id"]
    row = svc.get(rid, tenant, dom)
    if not row or row["kind"] != "analysis":
        raise KeyError(rid)
    a = row["payload"]
    if op == "unsubscribe":
        sub = key("watch", [uid, rid])
        if not svc.get(sub, tenant, dom):
            raise KeyError(sub)
        return save(sub, "watch", dict(uid=uid, asset=rid, disabled=True), b["version"])
    if op in ("approve", "retire"):
        if (ctx.role != "owner" and (op != "approve" or ctx.role != "reviewer")) or (op == "approve" and uid == a["author"]):
            raise PermissionError("independent_owner_required")
        if a["status"] != ("pending" if op == "approve" else "active"):
            raise GovernanceConflict("invalid_transition")
        if op == "retire":
            return save(rid, "analysis", dict(a, status="retired", retired_by=uid, retired_at=utc_now()), b["version"])
    if a["policy"] != ctx.policy_hash or a["revision"] != VERSION:
        raise GovernanceConflict("revalidation_required")
    spec = a["spec"]
    if op == "approve":
        if content_hash(query(spec)) != a["evidence"]:
            raise GovernanceConflict("data_changed")
        days = b.get("valid_days",90)
        if type(days) is not int or not 1 <= days <= 365:
            raise ValueError("invalid_approval_duration")
        expires = (datetime.now(timezone.utc)+timedelta(days=days)).isoformat()
        return save(rid, "analysis", dict(a, status="active", reviewer=uid, approved_at=utc_now(), expires_at=expires), b["version"])
    if a["status"] != "active" or datetime.fromisoformat(a["expires_at"]) <= datetime.now(timezone.utc):
        raise GovernanceConflict("not_approved")
    if op == "run":
        result = query(spec)
        return dict(result, asset_id=rid, asset_version=row["version"], approved_at=a["approved_at"])
    if op == "follow":
        start, end, fiscal = validate(spec)
        days = [start+i*DAY for i in range((end-start).days)
                if period(start+i*DAY, spec["grain"], fiscal, spec.get("week_start", 1)) == b["period"]]
        if not days or b["grain"] not in ("day", "week", "month"):
            raise ValueError("invalid_followup")
        spec = {k:v for k,v in spec.items() if k != "week_start"}
        return query(dict(spec, start=days[0].isoformat(), end=(days[-1]+DAY).isoformat(), grain=b["grain"]))
    if op == "drill":
        return query(spec, b["period"])
    sub = key("watch", [uid, rid])
    if op == "watch_status":
        item = svc.get(sub, tenant, dom)
        return dict(version=item["version"], **item["payload"]) if item else {"version":0}
    if op == "subscribe":
        threshold = b["threshold"]
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1e15:
            raise ValueError("invalid_threshold")
        return save(sub, "watch", dict(uid=uid, asset=rid, threshold=threshold), b.get("version", 0))
    if op == "check":
        watch = svc.get(sub, tenant, dom)
        if not watch or watch["payload"].get("disabled"):
            raise KeyError(sub)
        last = query(spec)["rows"][-1]
        if not last["complete"]:
            return dict(triggered=False, reason="incomplete_period")
        threshold = watch["payload"]["threshold"]
        triggered = last["value"] < threshold
        event = None
        if triggered:
            event = key("alert", [sub, watch["version"], last["period"]])
            if not svc.get(event, tenant, dom):
                save(event, "alert", dict(uid=uid, asset=rid, title=a["title"], threshold=threshold, observed=last, at=utc_now()))
        return dict(triggered=triggered, event=event, **last)
    raise KeyError(op)


def scan_watches(service):
    """Hourly leader task. Re-resolve each subscriber before reading data."""
    from sqlalchemy.exc import IntegrityError
    import logging
    with service.engine.connect() as conn:
        watches = conn.execute(select(records).where(records.c.kind == "watch")).mappings().all()
    checked = 0
    for row in watches:
        watch = row["payload"]
        if watch.get("disabled"):
            continue
        try:
            ctx = service.context(row["tenant"], watch["uid"], row["domain"])
            operate(service, ctx, "check", {"id": watch["asset"]})
            checked += 1
        except (GovernanceConflict, PermissionError, KeyError, IntegrityError):
            continue
        except Exception:
            logging.getLogger(__name__).warning("studio_watch_failed id=%s", row["id"])
    return checked


def chat_asset(title, tenant, user):
    from governance.context import current
    from governance.service import get_governance
    prior = current()
    if not prior or (tenant, user) != (prior.tenant, prior.user_id) or prior.project:
        raise PermissionError("domain_login_required")
    service = get_governance()
    ctx = service.context(tenant, user, prior.domain)
    if ctx.policy_hash != prior.policy_hash:
        raise PermissionError("domain_policy_changed")
    data = operate(service, ctx, "lookup", {"title": title})
    rows = data["rows"]
    def number(value):
        return "无记录" if value is None else f"{value:,}"
    lines = [f"{data['metric']} · {data['basis']}。共 {len(rows)} 个周期。",
             "", "| 周期 | 本期 | 累计 |", "|---|---:|---:|"]
    lines.extend(f"| {r['period']} | {number(r['value'])} | {number(r['cumulative'])} |" for r in rows[-36:])
    if len(rows) > 36:
        lines.append("\n只展示末尾 36 期，完整结果可在指标工作台查看。")
    if data["missing_days"]:
        lines.append(f"\n有 {data['missing_days']} 天无记录，累计从缺口处停止。")
    evidence = dict(asset_id=data["asset_id"], version=data["asset_version"],
                    approved_at=data["approved_at"], result_hash=content_hash(rows),
                    row_count=len(rows), rows=rows[-36:])
    return "\n".join(lines), evidence
