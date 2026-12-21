"""Score Edge captures against independent SQLite queries. No planner imports."""

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YEAR = "o.order_purchase_timestamp LIKE '2025-%'"
DONE = YEAR + " AND o.order_status='delivered'"
RJ = DONE + " AND c.customer_state='RJ'"
SOURCE = """ FROM olist_orders_dataset o
JOIN olist_customers_dataset c ON c.customer_id=o.customer_id
JOIN olist_order_items_dataset i ON i.order_id=o.order_id """
PRODUCT = " JOIN olist_products_dataset p ON i.product_id=p.product_id "
SELLER = " JOIN olist_sellers_dataset s ON i.seller_id=s.seller_id "


def expected(db):
    def query(sql):
        return db.execute(sql).fetchall()

    def categories(where, n):
        return query(
            "SELECT p.product_category_name, count(distinct o.order_id)"
            + SOURCE
            + PRODUCT
            + f" WHERE {where} GROUP BY 1 ORDER BY 2 DESC,1 LIMIT {n}"
        )

    def delta(axis, a, b):
        def totals(month):
            return dict(query(f"""SELECT {axis},count(*) FROM olist_orders_dataset o
                JOIN olist_customers_dataset c ON c.customer_id=o.customer_id
                WHERE substr(o.order_purchase_timestamp,1,7)='2025-{month}' GROUP BY 1"""))

        x, y = totals(a), totals(b)
        return [
            (k, x.get(k, 0), y.get(k, 0), y.get(k, 0) - x.get(k, 0)) for k in sorted(x.keys() | y.keys())
        ]

    core = [
        query(
            "SELECT c.customer_state,count(distinct i.order_id),sum(i.price)"
            + SOURCE
            + f" WHERE {DONE} GROUP BY 1 ORDER BY 3 DESC,1 LIMIT 3"
        ),
        query(
            "SELECT substr(o.order_purchase_timestamp,1,7),count(distinct i.order_id),sum(i.price)"
            + SOURCE
            + f" WHERE {RJ} GROUP BY 1 ORDER BY 1"
        ),
        categories(RJ + " AND substr(o.order_purchase_timestamp,6,2) IN ('01','02','03')", 5),
        query(
            "SELECT s.seller_state,sum(i.freight_value)"
            + SOURCE
            + SELLER
            + f" WHERE {YEAR} AND substr(o.order_purchase_timestamp,6,2)<='03' GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 5"
        ),
        delta("o.order_status", "11", "12"),
    ]
    states = query(
        "SELECT c.customer_state,sum(i.price)"
        + SOURCE
        + f" WHERE {YEAR} GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 3"
    )
    pairs = query(
        "SELECT s.seller_state,p.product_category_name,sum(i.price)"
        + SOURCE
        + PRODUCT
        + SELLER
        + f" WHERE {YEAR} GROUP BY 1,2 ORDER BY 1,3 DESC,2"
    )
    extra = [
        states,
        db.execute(
            """SELECT c.customer_city,count(*) FROM olist_customers_dataset c
                   JOIN olist_orders_dataset o ON c.customer_id=o.customer_id
                   WHERE c.customer_state=? AND substr(o.order_purchase_timestamp,1,4)='2025'
                   GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 5""",
            (states[0][0],),
        ).fetchall(),
        [r for state in sorted({p[0] for p in pairs}) for r in [t for t in pairs if t[0] == state][:2]],
        query("""SELECT payment_type,sum(payment_value),count(distinct order_id)
                 FROM olist_order_payments_dataset WHERE order_id IN
                 (SELECT order_id FROM olist_orders_dataset WHERE substr(order_purchase_timestamp,1,4)='2025')
                 GROUP BY 1 ORDER BY 1"""),
        sorted(delta("c.customer_state", "01", "03"), key=lambda r: (-r[-1], r[0]))[:3],
        None,
        categories(RJ, 3),
    ]
    delivered = query(
        "SELECT c.customer_state,count(*) FROM olist_orders_dataset o JOIN olist_customers_dataset c ON o.customer_id=c.customer_id WHERE "
        + DONE
        + " GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 5"
    )
    chosen = f"c.customer_state='{delivered[1][0]}' AND o.order_status='delivered'"
    total = query("SELECT SUM(price)" + SOURCE + " WHERE " + YEAR)[0][0]
    more = [
        [(k, x, x / total * 100) for k, x in states],
        delivered,
        categories(chosen + " AND " + YEAR, 3),
        categories(
            chosen + " AND substr(o.order_purchase_timestamp,1,7) BETWEEN '2026-01' AND '2026-03'", 3
        ),
        "分开查询",
        query(
            "SELECT c.customer_state,s.seller_state,count(distinct o.order_id)"
            + SOURCE
            + SELLER
            + " WHERE "
            + YEAR
            + " GROUP BY 1,2 ORDER BY 3 DESC,1,2 LIMIT 10"
        ),
        query(
            "SELECT state,avg(amount) FROM (SELECT c.customer_state state,o.order_id,sum(i.price) amount"
            + SOURCE
            + " WHERE "
            + YEAR
            + " GROUP BY 1,2) GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 3"
        ),
    ]
    ranked = query(
        "SELECT c.customer_state,count(*) FROM olist_orders_dataset o JOIN olist_customers_dataset c ON o.customer_id=c.customer_id WHERE "
        + YEAR
        + " GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 3"
    )
    cities = db.execute(
        "SELECT customer_city,count(*) FROM olist_customers_dataset JOIN olist_orders_dataset USING(customer_id) WHERE customer_state=? AND substr(order_purchase_timestamp,1,4)='2025' GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 3",
        (ranked[1][0],),
    ).fetchall()
    natural = [
        ranked,
        cities,
        db.execute(
            "SELECT payment_type,sum(payment_value) FROM olist_order_payments_dataset WHERE order_id IN (SELECT order_id FROM olist_orders_dataset JOIN olist_customers_dataset USING(customer_id) WHERE customer_state=? AND customer_city=? AND substr(order_purchase_timestamp,1,4)='2025') GROUP BY 1 ORDER BY 1",
            (ranked[1][0], cities[0][0]),
        ).fetchall(),
        "按支付流水汇总付款金额",
        query(
            "SELECT product_category_name,count(*) FROM olist_products_dataset JOIN olist_order_items_dataset USING(product_id) WHERE order_id IN (SELECT order_id FROM olist_orders_dataset WHERE order_purchase_timestamp LIKE '2025-%') GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 5"
        ),
        query(
            "SELECT c.customer_state,count(distinct o.order_id),sum(i.price)"
            + SOURCE
            + " WHERE "
            + YEAR
            + " GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 3"
        ),
        query(
            "SELECT substr(o.order_purchase_timestamp,1,7),count(distinct o.order_id),sum(i.price)"
            + SOURCE
            + " WHERE "
            + YEAR
            + " AND order_status='canceled' GROUP BY 1 ORDER BY 1"
        ),
    ]
    checks = [
        query(
            "SELECT order_status,count(*) FROM olist_orders_dataset WHERE substr(order_purchase_timestamp,1,7) BETWEEN '2026-01' AND '2026-03' GROUP BY 1 ORDER BY 1"
        ),
        query(
            "SELECT s.seller_state,count(distinct i.order_id)"
            + SOURCE
            + SELLER
            + " WHERE "
            + YEAR
            + " GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 3"
        ),
        states,
    ]
    return core, extra, more, natural, checks


def score(path, reference):
    data = json.loads(path.read_text(encoding="utf8"))
    events = [json.loads(s[6:]) for s in data["body"].splitlines() if s.startswith("data: {")]
    executed = any(
        e.get("type") == "tool_result"
        and e.get("tool_name") == "execute_sql"
        and e.get("status") == "success"
        for e in events
    )
    screen = data["screen"].rsplit("NexusMind Agent", 1)[-1]
    rows = [line.split("\t") for line in screen.splitlines() if "\t" in line][1:]
    if isinstance(reference, str):
        ok = not executed and reference in screen
        reference = None
    elif reference is None:
        ok = not executed and "客户州还是商家州" in screen
    else:

        def same(actual, wanted):
            try:
                return (
                    abs(float(actual) - wanted) < 0.005001
                    if isinstance(wanted, float)
                    else (
                        actual == str(wanted) or (type(wanted) is int and actual == format(wanted, ","))
                    )
                )
            except ValueError:
                return False

        ok = (
            executed
            and len(rows) == len(reference)
            and all(
                len(row) == len(ref) and all(same(a, b) for a, b in zip(row, ref))
                for row, ref in zip(rows, reference)
            )
        )
    if path.stem.startswith("guard") and path.stem.endswith("0"):
        chart = any(e.get("type") == "chart" for e in events)
        ok = chart and ok
    return dict(
        question=data["q"],
        seconds=round(data["seconds"], 2),
        executed=executed,
        expected_rows=None if reference is None else len(reference),
        shown=len(rows),
        passed=ok,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with sqlite3.connect((ROOT / "data/olist.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        core, extra, more, natural, checks = expected(db)
    results = {}
    for prefix in sys.argv[2:]:
        refs = (
            core
            if prefix in {"base", "trial", "final", "verify", "originB", "currentB"}
            else more if prefix.endswith("3") else natural if prefix.endswith("4") else extra
        )
        if prefix.startswith("guard"):
            refs = checks
        results[prefix] = [score(folder / f"{prefix}{i}.json", ref) for i, ref in enumerate(refs)]
    print(json.dumps(results, ensure_ascii=False, indent=2))
