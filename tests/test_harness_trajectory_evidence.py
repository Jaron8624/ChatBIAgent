import unittest

from harness.trajectory import trajectory


def seq(events):
    return [dict(thread_id="s", turn_id="r", item_id=str(i), cursor=i,
                 kind=e["type"], payload=e,
                 logical_item_id="r:tool:"+e["call_id"] if e.get("call_id") else f"r:event:{i}")
            for i,e in enumerate(events, 1)]


def turn(*body):
    return seq([dict(type="user",content="q"),dict(type="session",session_id="s",run_id="r"),*body,
                dict(type="finished",status="completed",accepted=True,session_id="s",run_id="r",
                     release=dict(tenant_id="lab",user_id="27"),model_used="qwen2.5:1.5b")])


READ = dict(business_select=True, executed=True, readonly_uri=True, sql_sha256="x")
START = dict(type="tool_start", call_id="c", tool_name="execute_sql", side_effect="read_only")
RESULT = dict(type="tool_result", call_id="c",tool_name="execute_sql",status="success",side_effect="read_only")
ANSWER = dict(type="answer", content="ok")


class TrajectoryAuditTest(unittest.TestCase):
    def test_actual_read_and_principal(self):
        result=trajectory(turn(START, RESULT, ANSWER),require_sql=True,sql_evidence=[READ],
                          strict=True,expected_principal={"tenant_id":"lab","user_id":27},
                          expected_model="qwen2.5:1.5b",read_only=True)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["physical_sql"],1)

    def test_guarded_sql_alias_requires_physical_evidence(self):
        a=turn({**START,"tool_name":"execute_sql_guarded"},
               {**RESULT,"tool_name":"execute_sql_guarded"},ANSWER)
        self.assertTrue(trajectory(a, require_sql=True, sql_evidence=[READ], strict=True)["passed"])
        self.assertIn("missing_physical_sql_evidence",trajectory(a, require_sql=True, sql_evidence=[])["issues"])

    def test_observation_is_not_physical_sql(self):
        a=turn(START,RESULT,ANSWER)
        self.assertIn("missing_physical_sql_evidence",trajectory(a,require_sql=True,sql_evidence=[])["issues"])
        self.assertIn("independent_sql_evidence_unreported",trajectory(a,require_sql=True,strict=True)["issues"])

    def test_duplicate_action_and_incomplete(self):
        self.assertIn("duplicate_tool_result",trajectory(turn(START,RESULT,RESULT,ANSWER))["issues"])
        self.assertIn("duplicate_tool_start",trajectory(turn(START,START,RESULT,ANSWER))["issues"])
        self.assertIn("unfinished_tools",trajectory(turn(START,ANSWER))["issues"])
        self.assertIn("tool_name_mismatch",trajectory(turn(START,{**RESULT,"tool_name":"other"},ANSWER))["issues"])

    def test_denial_and_no_sql(self):
        a=turn(ANSWER)
        self.assertTrue(trajectory(a,require_no_sql=True,sql_evidence=[],strict=True)["passed"])
        self.assertIn("unexpected_sql",trajectory(a,require_no_sql=True,sql_evidence=[READ])["issues"])
        self.assertIn("forbidden_side_effect",trajectory(turn({**START,"side_effect":"write"},RESULT,ANSWER),read_only=True)["issues"])
        self.assertIn("principal_mismatch",trajectory(a,expected_principal={"tenant_id":"other"})["issues"])

    def test_legacy_is_explicitly_unverifiable(self):
        a=turn(dict(type="tool_result",tool_name="execute_sql",status="success",side_effect="read_only"),ANSWER)
        self.assertTrue(trajectory(a,require_sql=True)["passed"])
        self.assertIn("tool_call_id_unreported",trajectory(a,require_sql=True)["warnings"])
        self.assertFalse(trajectory(a,require_sql=True,sql_evidence=[READ],strict=True)["passed"])

    def test_bad_cursor_failure_terminal_and_nodes(self):
        a=turn(dict(type="node_start",node="x"),ANSWER)
        self.assertIn("unfinished_nodes",trajectory(a)["issues"])
        b=turn(ANSWER);b[-1]["payload"]["status"]="timeout"
        self.assertIn("unsuccessful_terminal",trajectory(b)["issues"])
        c=turn(ANSWER);c[-1]["cursor"]=2
        self.assertIn("cursor_mismatch",trajectory(c)["issues"])
        self.assertIn("terminal",trajectory(turn(ANSWER)[:-1])["issues"])


if __name__ == "__main__":
    unittest.main()
