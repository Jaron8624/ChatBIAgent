import sqlite3
import unittest

from scripts.northwind_probe import score


class NorthwindEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.result = dict(expected=12, calls=["current"], finished=True, error=None, answer="12")
        self.payload = dict(ok=True, rows=[[12]], sql="SELECT 12")
        self.event = dict(tool_name="execute_sql_guarded", status="success",
                          call_id="current", result=self.payload)

    def test_execution_and_answer_are_separate(self):
        for answer, correct in [("12", True), ("1,2", False), ("13", False)]:
            self.result["answer"] = answer
            score(self.result, [self.event], self.db)
            self.assertTrue(self.result["ex"])
            self.assertEqual(self.result["correct"], correct)

    def test_reject_wrong_actual_or_wrong_replay(self):
        for rows, sql in [([[13]], "SELECT 12"), ([[12]], "SELECT 13"), ([], "SELECT 12")]:
            self.payload.update(rows=rows, sql=sql)
            score(self.result, [self.event], self.db)
            self.assertFalse(self.result["ex"])

    def test_foreign_call_or_preview_only_is_not_proof(self):
        for change in [dict(call_id="other"), dict(result=None, result_summary=self.payload)]:
            with self.assertRaises(ValueError):
                score(self.result, [dict(self.event, **change)], self.db)
            self.assertFalse(self.result["correct"])
