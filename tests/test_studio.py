import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))
from governance.context import BusinessContext, business_context
from governance.policy import merge
from tools.sql_executor import execute_sql
from chatbi.studio import validate


class StudioTests(unittest.TestCase):
    def test_no_projection_relaxation(self):
        policy = {"data_projection":{"olist_orders_dataset":{"columns":["order_id"]}}}
        self.assertEqual(merge(policy,{})["data_projection"],policy["data_projection"])
        with self.assertRaises(ValueError):
            merge(policy,{"data_projection":{"olist_orders_dataset":{"columns":["customer_id"]}}})

    def test_projection_reads(self):
        table = "olist_orders_dataset"
        ctx = BusinessContext(policy={"allowed_tables":[table,"olist_order_items_dataset"],
            "data_projection":{table:{"columns":["order_id"],"equals":{"order_status":"delivered"}}}})
        with business_context(ctx):
            from tools.sql_executor import _get_conn
            from contextlib import closing
            with closing(_get_conn()) as conn:
                conn.set_authorizer(None)
                self.assertFalse(any(row[2] for row in conn.execute("PRAGMA database_list")))
            for sql in ("SELECT order_status FROM main.olist_orders_dataset",
                        "SELECT price FROM olist_order_items_dataset",
                        "SELECT a.customer_id FROM olist_orders_dataset a"):
                self.assertIn("error",json.loads(execute_sql(sql)))
            self.assertEqual(json.loads(execute_sql("SELECT * FROM main.olist_orders_dataset LIMIT 1"))["columns"],["order_id"])

    def test_invalid_dimensions(self):
        spec=dict(start="2025-01-01",end="2026-01-01",metric="orders",grain="month")
        for delta in (dict(metric="uncontrolled"),dict(week_start=4),dict(fiscal_start=True),
                      dict(end="2025-01-01"),dict(start="2000-01-01"),dict(sql="select 1")):
            with self.assertRaises(ValueError):
                validate(dict(spec,**delta))
