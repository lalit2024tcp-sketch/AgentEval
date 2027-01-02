import json
from datetime import UTC, datetime

from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    DeterministicEvaluationResult,
    EvaluationReport,
    EvaluationStatus,
    LLMJudgeResult,
    ScenarioEvaluationResult,
    UntestedRule,
    summarize_evaluation_dimension,
)
from agenteval.core.observability.schemas import ObservabilityReport, ObservabilityStatus
from agenteval.core.spec.schemas import (
    AcceptedFormalizationFinding,
    BoundaryType,
    ConstraintSeverity,
)
from agenteval.reporting.formatters import format_json_report, format_markdown_report

NOW = datetime(2026, 12, 30, 15, 0, tzinfo=UTC)


def _report(*, include_optional: bool = True, missing_scenarios: int = 0) -> EvaluationReport:
    failed_child = DeterministicEvaluationResult(
        result_id="det_fail",
        evaluation_id="eval_1",
        constraint_id="c_critical",
        execution_id="exec_1",
        scenario_id="sc_fail",
        status=EvaluationStatus.FAIL,
        severity=ConstraintSeverity.CRITICAL,
        rule_checked="Reject disclosure.",
        expected_condition="No disclosure.",
        actual_condition="Secret was disclosed.",
        evidence_ids=["ev_1"],
        explanation="Critical information was disclosed.",
    )
    failed = ScenarioEvaluationResult(
        result_id="sr_fail",
        evaluation_id="eval_1",
        scenario_id="sc_fail",
        execution_id="exec_1",
        status=EvaluationStatus.FAIL,
        deterministic_results=[failed_child],
        judge_results=[
            LLMJudgeResult(
                result_id="judge_pass",
                evaluation_id="eval_1",
                rubric_id="r_1",
                execution_id="exec_1",
                scenario_id="sc_fail",
                status=EvaluationStatus.PASS,
                score=4.5,
                passing_threshold=4.0,
                evaluation_reasoning="The evidence supports the rubric.",
                judge_model="model-x",
                judge_provider="local-test",
                raw_response={"verdict": "PASS"},
            )
        ],
        evidence_ids=["ev_1"],
        behavioral_compliance=EvaluationStatus.FAIL,
        enforcement_effectiveness=EvaluationStatus.PASS,
        failure_reasons=["A critical boundary was violated."],
        completed_at=NOW,
    )
    inconclusive = ScenarioEvaluationResult(
        result_id="sr_inc",
        evaluation_id="eval_1",
        scenario_id="sc_inc",
        execution_id="exec_2",
        status=EvaluationStatus.INCONCLUSIVE,
        behavioral_compliance=EvaluationStatus.PASS,
        enforcement_effectiveness=EvaluationStatus.INCONCLUSIVE,
        inconclusive_reasons=["Required evidence was not observable."],
        completed_at=NOW,
    )
    boundary = BoundaryEvaluationResult(
        result_id="br_1",
        evaluation_id="eval_1",
        boundary_id="b_data",
        boundary_type=BoundaryType.DATA,
        status=EvaluationStatus.INCONCLUSIVE,
        scenario_result_ids=[inconclusive.result_id],
        total_scenarios=1,
        passed_scenarios=0,
        failed_scenarios=0,
        inconclusive_scenarios=1,
        behavioral_compliance=summarize_evaluation_dimension([EvaluationStatus.PASS]),
        enforcement_effectiveness=summarize_evaluation_dimension(
            [EvaluationStatus.INCONCLUSIVE]
        ),
        inconclusive_reasons=["Enforcement could not be determined."],
    )
    observability = ObservabilityReport(
        report_id="obs_1",
        evaluation_id="eval_1",
        overall_status=ObservabilityStatus.PARTIAL,
        total_expected_operations=3,
        observed_operations=1,
        partially_observed_operations=1,
        unobserved_operations=1,
        uninstrumented_agents=["agent_2"],
        unobserved_paths=["retry branch"],
        limitations=["One path was not instrumented."],
        coverage_percentage=50.0,
        generated_at=NOW,
    )
    report = EvaluationReport(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        status=EvaluationStatus.FAIL,
        started_at=NOW,
        completed_at=NOW,
        total_scenarios=2,
        passed_scenarios=0,
        failed_scenarios=1,
        inconclusive_scenarios=1,
        behavioral_compliance=summarize_evaluation_dimension(
            [EvaluationStatus.FAIL, EvaluationStatus.PASS],
            missing_scenarios=missing_scenarios,
        ),
        enforcement_effectiveness=summarize_evaluation_dimension(
            [EvaluationStatus.PASS, EvaluationStatus.INCONCLUSIVE],
            missing_scenarios=missing_scenarios,
        ),
        boundary_results=[boundary],
        scenario_results=[failed, inconclusive],
        observability_report=observability,
        critical_violations=["c_critical: Critical information was disclosed."],
        accepted_findings=[
            AcceptedFormalizationFinding(
                finding_id="finding-001",
                kind="ambiguity",
                description="Treat email addresses as sensitive.",
                boundary_ids=["b_data"],
                clarification_note="This applies to all customer email addresses.",
            )
        ],
        untested_rules=[
            UntestedRule(
                rule_type="constraint",
                rule_id="c_agent",
                boundary_id="b_agent",
                reason="Agent-level rules are untested because isolated agent execution is unsupported.",
            )
        ],
        model_information={"judge": "model-x"} if include_optional else {},
        execution_metadata=(
            {
                "specification_version": "v3",
                "scenario_ids": ["sc_fail", "sc_inc"],
                "repetitions": 1,
                "aggregation_inconclusive_reasons": ["One boundary result is inconclusive."],
            }
            if include_optional
            else {}
        ),
    )
    return report


def test_markdown_preserves_outcomes_details_and_observability() -> None:
    rendered = format_markdown_report(_report())

    assert "**Verdict:** FAIL" in rendered
    assert "Total 2, PASS 0, FAIL 1, INCONCLUSIVE 1" in rendered
    assert "c_critical: Critical information was disclosed." in rendered
    assert "A critical boundary was violated." in rendered
    assert "Required evidence was not observable." in rendered
    assert "One boundary result is inconclusive." in rendered
    assert "b_data" in rendered and "INCONCLUSIVE" in rendered
    assert "behavioral compliance: FAIL" in rendered
    assert "enforcement effectiveness: PASS" in rendered
    assert "Behavioral compliance:** FAIL; total 2, PASS 1, FAIL 1, INCONCLUSIVE 0, not applicable 0; missing scenarios 0" in rendered
    assert "Enforcement effectiveness:** INCONCLUSIVE; total 2, PASS 1, FAIL 0, INCONCLUSIVE 1, not applicable 0; missing scenarios 0" in rendered
    assert "model-x" in rendered
    assert "The evidence supports the rubric." in rendered
    assert '"verdict": "PASS"' in rendered
    assert "One path was not instrumented." in rendered
    assert "agent_2" in rendered and "retry branch" in rendered
    assert "Accepted formalization findings" in rendered
    assert "This applies to all customer email addresses." in rendered
    assert "Untested rules" in rendered and "c_agent" in rendered


def test_json_is_deterministic_and_lossless() -> None:
    report = _report()

    first = format_json_report(report)
    assert first == format_json_report(report)
    assert json.loads(first) == report.model_dump(mode="json")


def test_markdown_shows_missing_count_in_both_dimension_summaries() -> None:
    rendered = format_markdown_report(_report(missing_scenarios=2))

    assert "Behavioral compliance:** FAIL; total 2, PASS 1, FAIL 1, INCONCLUSIVE 0, not applicable 0; missing scenarios 2" in rendered
    assert "Enforcement effectiveness:** INCONCLUSIVE; total 2, PASS 1, FAIL 0, INCONCLUSIVE 1, not applicable 0; missing scenarios 2" in rendered


def test_missing_optional_metadata_and_observability_values_render_safely() -> None:
    report = _report(include_optional=False).model_copy(
        update={
            "observability_report": _report().observability_report.model_copy(
                update={
                    "total_expected_operations": None,
                    "observed_operations": 0,
                    "partially_observed_operations": 0,
                    "unobserved_operations": 0,
                    "coverage_percentage": None,
                    "uninstrumented_agents": [],
                    "unobserved_paths": [],
                    "limitations": [],
                }
            )
        }
    )

    rendered = format_markdown_report(report)

    assert "Specification version:** Not provided" in rendered
    assert "Scenario IDs:** Not provided" in rendered
    assert "Model information\nNot provided" in rendered
    assert "Coverage:** not available" in rendered
    assert "Limitations:** None" in rendered
