import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from chatbi.calendar_assets import match_calendar, render_calendar
from chatbi.semantic_layer import MetricPlanCompiler
from chatbi.text2sql_pipeline import SemanticCompilerRouter
from governance.context import business_context, BusinessContext


class CalendarAssets(unittest.TestCase):
    def test_closed_match(self):
        for question in ("2026年13月订单量", "2026年订单量环比", "2026至2025年订单量",
                         "2026年每月订单量同比", "2026年3月订单量，排除取消",
                         "2025年订单数; DELETE", "Northwind 2025年订单量", "2025年第四季度净销售额"):
            self.assertIsNone(match_calendar(question), question)

    def test_period_rollover(self):
        a = match_calendar("2024年2月销售额同比")
        self.assertEqual(a["filters"]["purchase_window"], ["2024-02-01", "2024-03-01"])
        self.assertEqual(a["prior"], ["2023-02-01", "2023-03-01"])
        self.assertEqual(match_calendar("2026年第一季度订单量环比")["prior"],
                         ["2025-10-01", "2026-01-01"])

    def test_no_partial_compile(self):
        for q in ("2025至2026年各城市订单量", "2025年订单量环比", "2025年上半年订单数"):
            self.assertFalse(SemanticCompilerRouter().compile_if_supported(q)["compiled"])

    def test_scope_loss(self):
        for q in ("2025年净销售额", "2025年含运费销售额", "2025年退款后销售额",
                  "2025年实际到账销售额", "2025年订单量按周统计"):
            self.assertFalse(SemanticCompilerRouter().compile_if_supported(q)["compiled"], q)

    def test_context_and_policy(self):
        for ctx in (BusinessContext(domain="other"), BusinessContext(project="custom")):
            with business_context(ctx):
                self.assertIsNone(match_calendar("2025年销售额"))
        with business_context(BusinessContext(policy={"allowed_tables": ["olist_orders_dataset"]})):
            route = SemanticCompilerRouter().compile_if_supported("2025年销售额")
            self.assertFalse(route["compiled"])
            self.assertIn("table_outside_business_domain", str(route["ir"]))

    def test_date_validation(self):
        for dates in (["2025-02-29", "2026-01-01"], ["2025-01-01' OR 1=1", "2026-01-01"],
                      ["2025-03-01", "2025-02-01"], ["2025-01-01"], [True, None]):
            with self.assertRaises(ValueError):
                MetricPlanCompiler().compile({"metrics": ["order_count"], "filters": {"purchase_window": dates}})

    def test_zero_and_incomplete_evidence(self):
        r = {"asset": match_calendar("2026年1月订单量同比"), "sql": "test"}
        result = SimpleNamespace(ok=True, repaired=False, sql="test", warnings=[],
                                 columns=["order_count", "previous_value", "first_order", "last_order"],
                                 rows=[[100, 0, "2025-01-01", "2026-02-01"]])
        self.assertIn("基期为零", render_calendar(r, result))
        result.rows[0][2] = "2025-02-01"
        self.assertIn("暂不计算", render_calendar(r, result))
        result.repaired = True
        self.assertIsNone(render_calendar(r, result))
        result.repaired = False
        result.sql = "changed"
        self.assertIsNone(render_calendar(r, result))
