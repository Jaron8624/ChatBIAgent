"""Descriptive analysis for complete calendar months. No customer IDs leave SQL."""
from datetime import date
from statistics import mean

from chatbi.studio import ORDERS, query, read, validate


def months(spec):
    start, end, _ = validate(spec)
    if spec["grain"] != "month" or start.day != 1 or end.day != 1:
        raise ValueError("whole_calendar_months_required")
    return start, end


def cohort(spec):
    start, end = months(spec)
    if spec["metric"] != "orders":
        raise ValueError("order_customers_only")
    second = date(start.year + int(start.month == 12), start.month % 12 + 1, 1)
    third = date(second.year + int(second.month == 12), second.month % 12 + 1, 1)
    if third > end or query(dict(spec, end=third.isoformat()))["missing_days"]:
        raise ValueError("two_complete_months_required")
    # Adjacent active cohorts use stable buyer IDs, not per-order customer IDs.
    sql = f"""SELECT
        COUNT(DISTINCT CASE WHEN order_purchase_timestamp < '{second}' THEN customer_unique_id END) AS buyers,
        COUNT(DISTINCT CASE WHEN order_purchase_timestamp >= '{second}' THEN customer_unique_id END) AS subsequent,
        COUNT(DISTINCT customer_unique_id) AS combined
        FROM {ORDERS} JOIN olist_customers_dataset USING(customer_id)
        WHERE order_purchase_timestamp >= '{start}' AND order_purchase_timestamp < '{third}'"""
    buyers, subsequent, combined = read(sql)[0]
    returning = buyers + subsequent - combined
    return dict(buyers=buyers, returning=returning, rate=returning/buyers if buyers else None,
                base=str(start)[:7], next_month=str(second)[:7])


def insights(spec):
    start, end = months(spec)
    rows = query(spec)["rows"]
    if len(rows) < 4 or not all(r["complete"] for r in rows):
        raise ValueError("four_complete_months_required")
    values = [r["value"] for r in rows]
    errors = [abs(mean(values[i-3:i])-values[i]) for i in range(3,len(values))]
    naive = [abs(values[i-1]-values[i]) for i in range(3,len(values))]
    report = dict(forecast=round(mean(values[-3:]), 2), backtest_n=len(errors),
                  mae=round(mean(errors), 2), previous_period_mae=round(mean(naive), 2))
    before, after = [dict((g["status"],g["value"]) for g in query(spec,r["period"])["groups"])
                     for r in rows[-2:]]
    report["drivers"] = sorted(
        [dict(group=k, delta=round(after.get(k,0)-before.get(k,0),2)) for k in sorted(before.keys() | after.keys())],
        key=lambda r: -abs(r["delta"]))
    if spec["metric"] == "orders":
        steps = ["order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date"]
        checks = ["COUNT(*) AS placed"]
        for i in range(len(steps)):
            condition = " AND ".join(f"{c} IS NOT NULL" for c in steps[:i+1])
            checks.append(f"SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS stage_{i}")
        counts = read(f"SELECT {', '.join(checks)} FROM {ORDERS} WHERE order_purchase_timestamp >= '{start}' AND order_purchase_timestamp < '{end}'")[0]
        report["funnel"] = [dict(stage=k,count=v) for k,v in zip(("下单","已批准","交给承运商","已送达"), counts)]
    return report
