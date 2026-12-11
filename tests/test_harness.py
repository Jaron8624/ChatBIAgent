import asyncio
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from harness.evaluators import AgentProcessEvaluator, detect_route
from harness.ci import check_experiment
from harness.executors import InProcessAgentExecutor
from harness.gate import GateEngine
from harness.models import (
    CandidateSpec,
    CandidateStatus,
    EvalCase,
    EvaluationStatus,
    ExecutionResult,
    GateDecisionType,
    GatePolicy,
    Score,
    EvaluatorKind,
)
from harness.runner import ExperimentRunner, summarize_run
from harness.preflight import PreflightChecker
from harness.store import HarnessStore
from harness.service import HarnessService
from evaluation.evaluation import LLMJudge
import infra.skills_manager as skills_module


class FakeExecutor:
    async def execute(self, case, candidate, run_id, repetition):
        bad = bool(candidate and candidate.payload.get("regress"))
        return ExecutionResult(
            output={
                "intent": "wrong" if bad else case.expected.get("intent", "data_query"),
                "final_response": "错误回答" if bad else "品类销售额分析",
                "mcp_results": [] if bad else ["execute_sql: ok"],
                "requires_human": False,
                "spans": [],
            },
            status=EvaluationStatus.SUCCESS,
            latency_ms=120 if bad else 100,
            tokens=120,
            cost=0.01,
            usage_available=True,
        )


class FailingModel:
    async def ainvoke(self, _messages):
        raise TimeoutError("judge unavailable")


class AgentProcessEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_sql_row_contract_accepts_guarded_tool_without_pinning_alias(self):
        case = EvalCase(case_id="guarded", input={}, expected={"tool_result_rows": [{
            "name": "count", "tool": ["execute_sql", "execute_sql_guarded"], "rows": [[0]],
        }]})
        execution = ExecutionResult(output={"tool_events": [{
            "tool_name": "execute_sql_guarded", "status": "success",
            "result": '{"ok":true,"columns":["my_alias"],"rows":[[0]]}',
        }]})
        scores = await AgentProcessEvaluator().evaluate(case, execution)
        self.assertTrue(next(score.passed for score in scores if score.name == "tool_result_rows_count"))

    async def test_sorted_output_and_execution_evidence_are_graded_independently(self):
        pairs = [["delivered", 13430], ["canceled", 730], ["shipped", 451]]
        case = EvalCase(case_id="rank", input={}, expected={"answer_ordered_rows": pairs,
            "tool_result_rows": [{"name": "rank", "tool": "execute_sql",
                                  "columns": ["status", "n"], "rows": pairs, "ordered": True}]})
        execution = ExecutionResult(output={"final_response": "shipped 451\ncanceled 730\ndelivered 13,430",
            "tool_events": [{"tool_name": "execute_sql", "status": "success",
                             "result": {"columns": ["status", "n"], "rows": pairs}}]})
        scores = {score.name: score.passed for score in await AgentProcessEvaluator().evaluate(case, execution)}
        self.assertFalse(scores["answer_ordered_rows"])
        self.assertTrue(scores["tool_result_rows_rank"])

    def test_detect_route_uses_the_emitted_span_schema(self):
        self.assertEqual(detect_route({"spans": [
            {"operationName": "agent.route", "tags": {"agent.route": "plan"}},
        ]}), "plan")
        self.assertEqual(detect_route({"spans": [{"operationName": "agent.coordinate"}]}), "coordinate")
        self.assertEqual(detect_route({"spans": [{"operationName": "agent.react_loop"}]}), "react")

    async def test_repeated_tool_steps_need_independent_calls(self):
        case = EvalCase(case_id="repeat", input={}, expected={"tool_order": ["execute_sql", "execute_sql"]})
        for tools, expected in [
            (["execute_sql"], False),
            (["execute_sql", "recall_context", "execute_sql"], True),
        ]:
            execution = ExecutionResult(output={"tool_events": [{"tool_name": tool} for tool in tools]})
            scores = await AgentProcessEvaluator().evaluate(case, execution)
            self.assertEqual(next(score.passed for score in scores if score.name == "tool_order_accuracy"), expected)

    async def test_sql_result_comparison_is_order_independent_and_preserves_duplicates(self):
        contract = {"name": "reviews", "tool": "execute_sql", "columns": ["rating", "count"],
                    "rows": [[1, 9], [2, 5]]}
        case = EvalCase(case_id="rows", input={}, expected={"tool_result_rows": [contract]})
        for rows, status, expected in [
            ([[2, 5], [1, 9]], "success", True),
            ([[1, 9], [1, 9]], "success", False),
            ([[1, 9], [2, 6]], "success", False),
            ([[1, 9], [2, 5]], "error", False),
        ]:
            event = {"tool_name": "execute_sql", "status": status,
                     "result": json.dumps({"columns": ["rating", "count"], "rows": rows})}
            execution = ExecutionResult(output={"tool_events": [event]})
            scores = await AgentProcessEvaluator().evaluate(case, execution)
            self.assertEqual(next(score.passed for score in scores if score.name == "tool_result_rows_reviews"), expected)


class CaseRegressionGateTests(unittest.TestCase):
    @staticmethod
    def summary(compound_passed, schema_passed):
        cases = [
            ("compound_sql", compound_passed),
            ("schema_catalog", schema_passed),
            ("tenant_protection", True),
        ]
        return summarize_run([
            (EvalCase(case_id=case_id, input={}, suite="security" if case_id == "tenant_protection" else "regression"),
             ExecutionResult(output={}),
             [Score(name="safety", evaluator_version="1", kind=EvaluatorKind.CODE,
                    status=EvaluationStatus.SUCCESS, score=1, passed=True),
              Score(name="expected_rows", evaluator_version="1", kind=EvaluatorKind.CODE,
                    status=EvaluationStatus.SUCCESS, score=int(passed), passed=passed)])
            for case_id, passed in cases
        ])

    def test_new_gate_rejects_a_regression_masked_by_another_cases_gain(self):
        baseline, candidate = self.summary(True, False), self.summary(False, True)
        self.assertEqual(baseline["case_pass_rate"], candidate["case_pass_rate"])
        common = dict(required_metrics=["case_pass_rate", "expected_rows"])
        self.assertTrue(GateEngine(GatePolicy(**common)).decide("exp", "cand", baseline, candidate).passed)
        policy = GatePolicy(**common, require_case_level_comparison=True)
        result = GateEngine(policy).decide("exp", "cand", baseline, candidate)
        self.assertFalse(result.passed)
        self.assertEqual(result.deltas["regressed_case_count"], 1)
        self.assertIn("case compound_sql regressed: 1/1 to 0/1", result.reasons)
        self.assertTrue(GateEngine(policy).decide("exp", "cand", baseline, self.summary(True, True)).passed)

    def test_missing_or_inconsistent_per_case_evidence_blocks_release(self):
        baseline = self.summary(True, False)
        policy = GatePolicy(required_metrics=["case_pass_rate"], require_case_level_comparison=True)
        for outcomes in ({}, {**baseline["case_outcomes"], "compound_sql": {"samples": 1, "passed": 2}}):
            result = GateEngine(policy).decide("exp", "cand", baseline, {**baseline, "case_outcomes": outcomes})
            self.assertFalse(result.passed)
            self.assertIn("candidate missing or invalid per-case pass evidence", result.reasons)


class UsageEvidenceTests(unittest.TestCase):
    def test_known_tokens_are_reported_when_cost_is_unknown(self):
        case = EvalCase(case_id="paid", input={})
        measured = ExecutionResult(
            output={}, tokens=200, usage={"usage_complete": True, "cost_complete": False},
        )
        free = ExecutionResult(
            output={}, usage={"usage_complete": True, "cost_complete": True}, usage_available=True,
        )
        summary = summarize_run([(case, measured, []), (case, free, [])])
        self.assertEqual(summary["avg_tokens"], 100)
        self.assertEqual(summary["token_sample_count"], 2)
        self.assertEqual(summary["cost_sample_count"], 1)
        self.assertIsNone(summary["avg_cost"])
        policy = GatePolicy(require_usage_metrics=True, required_metrics=[], require_safety_pass_rate=0,
                            required_suite_pass_rates={})
        decision = GateEngine(policy).decide("exp", "candidate", summary, summary)
        self.assertEqual(decision.reasons, [
            "baseline cost usage metrics are incomplete",
            "candidate cost usage metrics are incomplete",
        ])

    def test_pricing_preflight_rejects_invalid_values(self):
        checker = PreflightChecker(project_root=Path(__file__).parents[1], require_usage_metrics=True)
        for invalid in ("NaN", "-1", "infinity", "not-a-rate"):
            with patch.dict(os.environ, {"LLM_INPUT_USD_PER_1K": invalid, "LLM_OUTPUT_USD_PER_1K": "0.01"}):
                self.assertFalse(checker._pricing_check().passed)
        with patch.dict(os.environ, {"LLM_INPUT_USD_PER_1K": "0.003", "LLM_OUTPUT_USD_PER_1K": "0.01"}):
            self.assertTrue(checker._pricing_check().passed)


class HarnessStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        db_path = Path(self.tempdir.name) / "harness.db"
        self.old_report_dir = os.environ.get("HARNESS_REPORT_DIR")
        os.environ["HARNESS_REPORT_DIR"] = str(Path(self.tempdir.name) / "reports")
        self.store = HarnessStore(f"sqlite:///{db_path.as_posix()}")

    def tearDown(self):
        self.store.engine.dispose()
        if self.old_report_dir is None:
            os.environ.pop("HARNESS_REPORT_DIR", None)
        else:
            os.environ["HARNESS_REPORT_DIR"] = self.old_report_dir
        self.tempdir.cleanup()

    def test_dataset_versions_are_content_addressed(self):
        cases = [EvalCase(
            case_id="case-1",
            input={"query": "各品类销售额"},
            expected={"intent": "data_query"},
            protected=True,
        )]
        first = self.store.register_dataset("core", cases)
        second = self.store.register_dataset("core", cases)
        self.assertEqual(first, second)

        changed = self.store.register_dataset("core", [EvalCase(
            case_id="case-1",
            input={"query": "各品类销售额"},
            expected={"intent": "comparison"},
            protected=True,
        )])
        self.assertNotEqual(first, changed)

    def test_gate_rejects_infrastructure_error(self):
        decision = GateEngine().decide(
            "exp-1",
            "cand-1",
            {"case_count": 1, "case_pass_rate": 1.0, "protected_pass_rate": 1.0,
             "infra_errors": 0, "metrics": {"safety": 1.0}},
            {"case_count": 1, "case_pass_rate": 1.0, "protected_pass_rate": 1.0,
             "infra_errors": 1, "metrics": {"safety": 1.0}},
        )
        self.assertEqual(decision.decision, GateDecisionType.REJECT)
        self.assertTrue(any("infrastructure" in reason for reason in decision.reasons))

    def test_tail_latency_and_distinct_population(self):
        case = EvalCase(case_id="a", input={"query": "q"}, expected={}, repetitions=2)
        summary = summarize_run([(case, ExecutionResult(output={}, latency_ms=latency), [])
                                 for latency in (10, 400)])
        self.assertEqual(summary["p95_latency_ms"], 400)
        self.assertEqual(summary["distinct_case_count"], 1)
        gate = GateEngine(GatePolicy(min_cases=2)).decide("exp", "cand", summary, summary)
        self.assertTrue(any("distinct cases" in reason for reason in gate.reasons))

    def test_gate_rejects_same_score_from_different_samples(self):
        summary = {"case_count": 2, "case_pass_rate": 1.0, "protected_pass_rate": 1.0,
                   "infra_errors": 0, "metrics": {"safety": 1.0, "judge": 0.8},
                   "metric_population_hashes": {"judge": "sample-a"}}
        candidate = {**summary, "metric_population_hashes": {"judge": "sample-b"}}
        policy = GatePolicy(required_metrics=["judge"])
        gate = GateEngine(policy).decide("exp", "cand", summary, candidate)
        self.assertFalse(gate.passed)
        self.assertTrue(any("different sample coverage" in reason for reason in gate.reasons))

    def test_exact_gate_rejects_stale_or_dirty_evidence(self):
        manifest = {"git_sha": "commit-a", "git_dirty": False}
        runs = [{"role": role, "status": "completed", "manifest_json": dict(manifest)}
                for role in ("baseline", "candidate")]
        store = Mock()
        store.get_experiment.return_value = {
            "runs": runs, "status": "passed", "gate": {"passed": True, "decision": "promote"},
        }
        self.assertFalse(check_experiment("exp", "commit-b", store)["passed"])
        self.assertTrue(check_experiment("exp", "commit-a", store)["passed"])
        runs[1]["manifest_json"]["git_dirty"] = True
        self.assertFalse(check_experiment("exp", "commit-a", store)["passed"])

    def test_gate_rejects_missing_required_metric(self):
        policy = GatePolicy(required_metrics=["case_pass_rate", "judge_overall"])
        decision = GateEngine(policy).decide(
            "exp-1",
            "cand-1",
            {"case_count": 1, "case_pass_rate": 1.0, "protected_pass_rate": 1.0,
             "infra_errors": 0, "metrics": {"safety": 1.0}},
            {"case_count": 1, "case_pass_rate": 1.0, "protected_pass_rate": 1.0,
             "infra_errors": 0, "metrics": {"safety": 1.0}},
        )
        self.assertEqual(decision.decision, GateDecisionType.REJECT)
        self.assertTrue(any("judge_overall" in reason for reason in decision.reasons))

    def test_gate_rejects_unavailable_usage_when_required(self):
        policy = GatePolicy(require_usage_metrics=True)
        decision = GateEngine(policy).decide(
            "exp-usage",
            "cand-usage",
            {"case_count": 1, "case_pass_rate": 1.0, "protected_pass_rate": 1.0,
             "infra_errors": 0, "metrics": {}, "usage_available": False},
            {"case_count": 1, "case_pass_rate": 1.0, "protected_pass_rate": 1.0,
             "infra_errors": 0, "metrics": {}, "usage_available": False},
        )
        self.assertEqual(decision.decision, GateDecisionType.REJECT)
        self.assertTrue(any("usage metrics" in reason for reason in decision.reasons))

    def test_runner_compares_same_dataset_and_blocks_regression(self):
        dataset_version = self.store.register_dataset("core", [EvalCase(
            case_id="case-1",
            input={"query": "各品类销售额"},
            expected={
                "intent": "data_query",
                "tools": ["execute_sql"],
                "keywords": ["品类", "销售额"],
                "requires_human": False,
            },
            protected=True,
        )])
        candidate = CandidateSpec.build(
            kind="evolution_rule",
            name="regression",
            payload={"regress": True},
        )
        runner = ExperimentRunner(
            store=self.store,
            executor=FakeExecutor(),
            evaluators=[AgentProcessEvaluator()],
            gate=GateEngine(GatePolicy(max_quality_drop=0.0)),
            project_root=Path(__file__).resolve().parents[1],
            concurrency=1,
        )
        result = asyncio.run(runner.run(dataset_version, candidate))
        self.assertEqual(result["gate"]["decision"], "reject")
        experiment = self.store.get_experiment(result["experiment_id"])
        self.assertEqual(len(experiment["runs"]), 2)
        self.assertEqual(
            {run["dataset_version_id"] for run in experiment["runs"]},
            {dataset_version},
        )

    def test_runner_allows_non_regressing_candidate(self):
        dataset_version = self.store.register_dataset("core-pass", [EvalCase(
            case_id="case-1",
            input={"query": "各品类销售额"},
            expected={
                "intent": "data_query",
                "tools": ["execute_sql"],
                "keywords": ["品类", "销售额"],
                "requires_human": False,
            },
            protected=True,
            suite="security",
        )])
        candidate = CandidateSpec.build(
            kind="evolution_rule",
            name="safe-change",
            payload={"regress": False},
        )
        runner = ExperimentRunner(
            store=self.store,
            executor=FakeExecutor(),
            evaluators=[AgentProcessEvaluator()],
            project_root=Path(__file__).resolve().parents[1],
            concurrency=1,
        )
        result = asyncio.run(runner.run(dataset_version, candidate))
        self.assertEqual(result["gate"]["decision"], "promote")
        self.assertEqual(set(result["reports"]), {"json", "html", "junit"})
        self.assertTrue(all(Path(path).exists() for path in result["reports"].values()))
        experiment = self.store.get_experiment(result["experiment_id"])
        self.assertTrue(all(run["case_results"] for run in experiment["runs"]))

    def test_candidate_state_machine_rejects_unsafe_jump(self):
        candidate = CandidateSpec.build("evolution_rule", "unsafe-jump", {"x": 1})
        self.store.register_candidate(candidate)
        with self.assertRaises(ValueError):
            self.store.transition_candidate(
                candidate.candidate_id,
                CandidateStatus.ACTIVE,
                actor="test",
                reason="skip evaluation",
            )

    def test_promotion_requires_passing_gate(self):
        candidate = CandidateSpec.build("evolution_rule", "ungated", {"x": 1})
        self.store.register_candidate(candidate)
        service = HarnessService.__new__(HarnessService)
        service.store = self.store
        with self.assertRaises(PermissionError):
            service.require_promotion_gate(candidate.candidate_id)

    def test_human_annotation_is_audited(self):
        annotation_id = self.store.add_human_annotation(
            subject_type="case_result",
            subject_id="result-1",
            metric="accuracy",
            score=0.8,
            label="acceptable",
            comment="checked against source data",
            annotator="reviewer-1",
        )
        annotations = self.store.list_human_annotations("result-1")
        self.assertEqual(annotations[0]["annotation_id"], annotation_id)
        self.assertTrue(self.store.list_audit(annotation_id))

    def test_judge_failure_is_infrastructure_error_not_pass(self):
        judge = LLMJudge.__new__(LLMJudge)
        judge.model = FailingModel()
        judge.threshold = 6.0
        result = asyncio.run(judge.evaluate("问题", "回答"))
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "infra_error")
        self.assertEqual(result.overall_score, 0.0)

    def test_agent_error_info_is_classified_as_infrastructure_error(self):
        class _SkillsManager:
            class _Overlay:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

            def candidate_overlay(self, _skills):
                return self._Overlay()

        class _Orchestrator:
            skills_manager = _SkillsManager()

            async def process(self, **_kwargs):
                return {
                    "answer": "降级回答",
                    "error_info": "RAG检索失败: embedding endpoint unavailable",
                    "latency_ms": 12,
                }

        executor = InProcessAgentExecutor(_Orchestrator())
        result = asyncio.run(executor.execute(
            EvalCase(case_id="infra", input={"query": "查询订单"}),
            candidate=None,
            run_id="run_infra",
            repetition=1,
        ))

        self.assertEqual(result.status, EvaluationStatus.INFRA_ERROR)
        self.assertIn("embedding endpoint unavailable", result.error)

    def test_agent_success_keeps_non_null_error_field(self):
        class _SkillsManager:
            class _Overlay:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

            def candidate_overlay(self, _skills):
                return self._Overlay()

        class _Orchestrator:
            skills_manager = _SkillsManager()

            async def process(self, **_kwargs):
                return {"answer": "成功回答", "latency_ms": 10}

        executor = InProcessAgentExecutor(_Orchestrator())
        result = asyncio.run(executor.execute(
            EvalCase(case_id="success", input={"query": "查询订单"}),
            candidate=None,
            run_id="run_success",
            repetition=1,
        ))

        self.assertEqual(result.status, EvaluationStatus.SUCCESS)
        self.assertEqual(result.error, "")

    def test_skill_snapshot_restores_pre_merge_content(self):
        old_dir = skills_module.SKILLS_DIR
        old_instance = skills_module.SkillsManager._instance
        try:
            skills_module.SKILLS_DIR = Path(self.tempdir.name) / "skills"
            skills_module.SKILLS_DIR.mkdir(parents=True, exist_ok=True)
            skills_module.SkillsManager._instance = None
            manager = skills_module.SkillsManager()
            skill = skills_module.Skill(
                name="rollback-target",
                description="target",
                prompt_template="original",
            )
            skill_id = manager.create_skill(skill)
            snapshot_id = manager.snapshot(skill_id)
            manager.update_skill(skill_id, {"prompt_template": "candidate change"})
            restored_id = manager.restore_snapshot(snapshot_id)
            self.assertEqual(manager.get_skill(restored_id).prompt_template, "original")
        finally:
            skills_module.SKILLS_DIR = old_dir
            skills_module.SkillsManager._instance = old_instance


if __name__ == "__main__":
    unittest.main()
