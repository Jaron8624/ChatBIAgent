"""Small SQLite fixtures only. Detach all read-only source files before executing a query."""
from pathlib import Path
import re
import sqlite3
import time


def validate_projection(mapping):
    def identifier(s):
        return isinstance(s, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("empty_data_projection")
    for name, rule in mapping.items():
        if not identifier(name.removeprefix("chinook.")) or not isinstance(rule, dict):
            raise ValueError("invalid_projection")
        cols = rule.get("columns")
        filters = rule.get("equals", {})
        if (set(rule) - {"columns", "equals"} or not isinstance(cols, list) or not cols
                or not all(identifier(c) for c in cols) or len(set(cols)) != len(cols)
                or not isinstance(filters, dict)
                or any(not identifier(k) or type(v) not in (int, str) for k, v in filters.items())):
            raise ValueError("invalid_projection_fields")


def projected(source, policy):
    mapping = policy["data_projection"]
    validate_projection(mapping)
    target = sqlite3.connect(":memory:", uri=True)
    target.row_factory = sqlite3.Row
    try:
        target.execute("ATTACH DATABASE ':memory:' AS chinook")
        deadline = time.monotonic() + 10
        sources = {r[1]:r[2] for r in source.execute("PRAGMA database_list")}
        attached = set()
        target.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)

        remaining = 250000
        for table, rule in mapping.items():
            if table not in policy.get("allowed_tables", []):
                continue
            schema, name = table.split(".") if "." in table else ("main", table)
            qualified = f'{schema}."{name}"'
            alias = "src_" + schema
            if alias not in attached:
                uri = Path(sources[schema]).resolve().as_uri() + "?mode=ro"
                target.execute(f"ATTACH DATABASE ? AS {alias}", (uri,))
                attached.add(alias)
            fields = {r[1] for r in target.execute(f'PRAGMA {alias}.table_info("{name}")')}
            cols = rule["columns"]
            filters = rule.get("equals", {})
            if not set(cols).union(filters) <= fields:
                raise ValueError("projection_schema_changed")
            columns = ", ".join(f'"{c}"' for c in cols)
            where = " AND ".join(f'"{c}" = ?' for c in filters) or "1"
            target.execute(
                f'CREATE TABLE {qualified} AS SELECT {columns} FROM {alias}."{name}" '
                f'WHERE {where} LIMIT ?', (*filters.values(), remaining + 1))
            remaining -= target.execute(f"SELECT COUNT(*) FROM {qualified}").fetchone()[0]
            if remaining < 0 or time.monotonic() >= deadline:
                raise ValueError("projection_capacity_exceeded")
        for alias in attached:
            target.execute(f"DETACH DATABASE {alias}")
        target.set_progress_handler(None, 0)
        return target
    except BaseException:
        target.close()
        raise
