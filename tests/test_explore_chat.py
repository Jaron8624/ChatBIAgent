import unittest

from chatbi.explore_chat import Clarify, compile_plan, plan, related


class ChatAnalysis(unittest.TestCase):
    def test_model_cannot_add_unknown_fields(self):
        spec = plan("2025年按客户州统计订单量", hint={"groups": ["seller_state"], "metrics": ["secret"]})
        self.assertEqual(spec["model_fields"], [])
        self.assertNotIn("seller_state", compile_plan(spec)[0])

    def test_only_visible_ranks(self):
        previous = plan("2025年按客户州统计订单量取前五名")
        previous["values"] = ["RJ", "PE"]
        with self.assertRaises(Clarify):
            plan("那第三名呢", previous)
        current = plan("那第二名呢，按品类看", previous)
        self.assertEqual(current["filters"], {"customer_state": "PE"})
        self.assertNotIn("customer_state", previous["filters"])

    def test_date_switch(self):
        previous = plan("2025年按客户州统计已送达订单量取前五名")
        current = plan("换成2026年第一季度，其他条件不变", previous)
        self.assertEqual(current["window"], ["2026-01-01", "2026-04-01", ""])
        self.assertEqual(current["limit"], 5)
        self.assertEqual(current["filters"], {"status": "delivered"})

    def test_grain_guard(self):
        with self.assertRaises(Clarify):
            compile_plan(plan("2025年按商家州统计实付金额"))

    def test_ambiguous_axis(self):
        with self.assertRaises(Clarify):
            plan("2025年按州统计订单量")

    def test_guard_literals(self):
        spec = plan("2025年按客户州统计订单量")
        spec["filters"] = {"category": "x' OR 1=1"}
        with self.assertRaises(Clarify):
            compile_plan(spec)

    def test_skips_other_catalogs(self):
        self.assertFalse(related("按发票金额分析", {"groups": ["month"]}))
        self.assertFalse(related("只看RJ州", {}))

    def test_domain_override_uses_original_router(self):
        from governance.context import BusinessContext, business_context

        for ctx in [BusinessContext(project="custom"), BusinessContext(domain="finance")]:
            with business_context(ctx):
                self.assertFalse(related("2025年按客户州统计订单量", {}))

    def test_colloquial_unit_needs_model_agreement(self):
        q = "2025年各商家州成交几笔"
        with self.assertRaises(Clarify):
            plan(q, hint={"metrics": ["items"]})
        self.assertEqual(plan(q, hint={"metrics": ["orders"]})["metrics"], ["orders"])

    def test_existing_calendar_keeps_chart_and_model_free_execution(self):
        self.assertFalse(related("2026年第一季度各订单状态订单量", {}))

    def test_explicit_unit_wins(self):
        spec = plan("2025年各商家州卖了几单，取前三名", hint={"metrics": ["sales"]})
        self.assertEqual(spec["metrics"], ["orders"])

    def test_limits(self):
        for q in ("前101名", "前零名", "前二十名", "前0名"):
            with self.assertRaises(Clarify):
                plan("2025年按客户州统计订单量取" + q)

    def test_month_gap_exclusion(self):
        sql, _ = compile_plan(plan("2025年1月和3月对比各客户州订单量"))
        self.assertIn("IN ('2025-01','2025-03')", sql)

    def test_multiple_axes(self):
        sql, _ = compile_plan(plan("2025年按客户州和商家州统计订单量"))
        self.assertIn("COUNT(DISTINCT order_id)", sql)
        self.assertIn("GROUP BY 1, 2", sql)
        self.assertNotIn("payments", sql)
