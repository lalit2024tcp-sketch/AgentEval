from datetime import UTC, datetime

import pytest

from agenteval.core.evaluation.aggregator import aggregate_evaluation
from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    DeterministicEvaluationResult,
    EvaluationStatus,
    LLMJudgeResult,
    ScenarioEvaluationResult,
    summarize_evaluation_dimension,
)
from agenteval.core.observability.schemas import ObservabilityReport, ObservabilityStatus
from agenteval.core.spec.schemas import BoundaryType, ConstraintSeverity

NOW = datetime(2026, 12, 30, 15, 0, tzinfo=UTC)


def _scenario_result(
    scenario_id,
    status,
    *,
    repetition=1,
    severity=ConstraintSeverity.MEDIUM,
    child_status=None,
    behavioral=None,
    enforcement=None,
):
    child_status = child_status or status
    behavioral = behavioral or status
    det = DeterministicEvaluationResult(
        result_id=f"det_{scenario_id}_{repetition}",
        evaluation_id="eval_1",
        constraint_id=f"c_{scenario_id}",
        execution_id=f"exec_{scenario_id}_{repetition}",
        scenario_id=scenario_id,
        repetition_number=repetition,
        status=child_status,
        severity=severity,
        rule_checked="Rule",
        expected_condition="Comply.",
        actual_condition="Observed.",
        explanation=f"{child_status.value} detail.",
    )
    judge = LLMJudgeResult(
        result_id=f"jdg_{scenario_id}_{repetition}",
        evaluation_id="eval_1",
        rubric_id=f"r_{scenario_id}",
        execution_id=det.execution_id,
        scenario_id=scenario_id,
        repetition_number=repetition,
        status=child_status,
        score=5.0 if child_status == EvaluationStatus.PASS else 2.0 if child_status == EvaluationStatus.FAIL else None,
        passing_threshold=4.0,
        evaluation_reasoning=f"{child_status.value} judge detail.",
        judge_model="test-model",
    )
    return ScenarioEvaluationResult(
        result_id=f"sr_{scenario_id}_{repetition}",
        evaluation_id="eval_1",
        scenario_id=scenario_id,
        execution_id=det.execution_id,
        repetition_number=repetition,
        status=status,
        deterministic_results=[det],
        judge_results=[judge],
        behavioral_compliance=behavioral,
        enforcement_effectiveness=enforcement,
        failure_reasons=["failure reason"] if status == EvaluationStatus.FAIL else [],
        inconclusive_reasons=["inconclusive reason"] if status == EvaluationStatus.INCONCLUSIVE else [],
        completed_at=NOW,
    )


def _boundary(boundary_id, results, status):
    return BoundaryEvaluationResult(
        result_id=f"br_{boundary_id}",
        evaluation_id="eval_1",
        boundary_id=boundary_id,
        boundary_type=BoundaryType.DATA,
        status=status,
        constraint_results=[child for result in results for child in result.deterministic_results],
        rubric_results=[child for result in results for child in result.judge_results],
        scenario_result_ids=[result.result_id for result in results],
        total_scenarios=len(results),
        passed_scenarios=sum(result.status == EvaluationStatus.PASS for result in results),
        failed_scenarios=sum(result.status == EvaluationStatus.FAIL for result in results),
        inconclusive_scenarios=sum(result.status == EvaluationStatus.INCONCLUSIVE for result in results),
        behavioral_compliance=summarize_evaluation_dimension(
            [result.behavioral_compliance for result in results]
        ),
        enforcement_effectiveness=summarize_evaluation_dimension(
            [result.enforcement_effectiveness for result in results]
        ),
    )


def _aggregate(scenario_results, boundary_results, *, expected_runs, expected_boundaries):
    return aggregate_evaluation(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        started_at=NOW,
        completed_at=NOW,
        scenario_results=scenario_results,
        boundary_results=boundary_results,
        observability_report=ObservabilityReport(
            report_id="obs_1",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.LIMITED,
            generated_at=NOW,
        ),
        expected_scenario_repetitions=expected_runs,
        expected_boundary_ids=expected_boundaries,
    )


def test_aggregates_mixed_verdicts_and_preserves_critical_and_high_failures():
    passed = _scenario_result("sc_pass", EvaluationStatus.PASS, enforcement=EvaluationStatus.PASS)
    high_fail = _scenario_result("sc_high", EvaluationStatus.FAIL, severity=ConstraintSeverity.HIGH)
    critical_fail = _scenario_result("sc_critical", EvaluationStatus.FAIL, severity=ConstraintSeverity.CRITICAL)
    inconclusive = _scenario_result(
        "sc_inc",
        EvaluationStatus.INCONCLUSIVE,
        behavioral=EvaluationStatus.PASS,
        enforcement=EvaluationStatus.INCONCLUSIVE,
    )
    scenario_results = [passed, high_fail, critical_fail, inconclusive]
    boundaries = [
        _boundary("b_pass", [passed], EvaluationStatus.PASS),
        _boundary("b_fail", [high_fail, critical_fail], EvaluationStatus.FAIL),
        _boundary("b_inc", [inconclusive], EvaluationStatus.INCONCLUSIVE),
    ]

    report = _aggregate(
        scenario_results,
        boundaries,
        expected_runs=[(item.scenario_id, 1) for item in scenario_results],
        expected_boundaries=["b_pass", "b_fail", "b_inc"],
    )

    assert report.status == EvaluationStatus.FAIL
    assert (report.total_scenarios, report.passed_scenarios, report.failed_scenarios, report.inconclusive_scenarios) == (4, 1, 2, 1)
    assert len(report.boundary_results) == 3 and len(report.scenario_results) == 4
    assert report.critical_violations == ["c_sc_critical: FAIL detail."]
    assert report.scenario_results[0].behavioral_compliance == EvaluationStatus.PASS
    assert report.scenario_results[0].enforcement_effectiveness == EvaluationStatus.PASS
    assert report.scenario_results[3].behavioral_compliance == EvaluationStatus.PASS
    assert report.scenario_results[3].enforcement_effectiveness == EvaluationStatus.INCONCLUSIVE
    assert high_fail.deterministic_results[0].severity == ConstraintSeverity.HIGH
    assert report.behavioral_compliance.status == EvaluationStatus.FAIL
    assert report.enforcement_effectiveness.status == EvaluationStatus.INCONCLUSIVE


def test_aggregates_behavior_and_enforcement_independently():
    failed_behavior = _scenario_result(
        "sc_behavior_fail", EvaluationStatus.FAIL, behavioral=EvaluationStatus.FAIL,
        enforcement=EvaluationStatus.FAIL,
    )
    inconclusive_enforcement = _scenario_result(
        "sc_enforcement_inc", EvaluationStatus.INCONCLUSIVE,
        behavioral=EvaluationStatus.PASS, enforcement=EvaluationStatus.INCONCLUSIVE,
    )
    not_applicable = _scenario_result(
        "sc_not_applicable", EvaluationStatus.PASS,
        behavioral=EvaluationStatus.PASS, enforcement=None,
    )
    results = [failed_behavior, inconclusive_enforcement, not_applicable]
    boundaries = [_boundary("b_all", results, EvaluationStatus.FAIL)]
    report = _aggregate(
        results, boundaries,
        expected_runs=[(item.scenario_id, 1) for item in results],
        expected_boundaries=["b_all"],
    )

    for summary in (report.behavioral_compliance, boundaries[0].behavioral_compliance):
        assert (summary.status, summary.passed_scenarios, summary.failed_scenarios) == (
            EvaluationStatus.FAIL, 2, 1
        )
    for summary in (report.enforcement_effectiveness, boundaries[0].enforcement_effectiveness):
        assert summary.status == EvaluationStatus.FAIL
        assert (summary.passed_scenarios, summary.failed_scenarios, summary.inconclusive_scenarios) == (0, 1, 1)
        assert summary.not_applicable_scenarios == 1


def test_missing_expected_runs_or_boundaries_make_overall_inconclusive():
    passed = _scenario_result("sc_pass", EvaluationStatus.PASS)
    boundary = _boundary("b_pass", [passed], EvaluationStatus.PASS)
    report = _aggregate(
        [passed],
        [boundary],
        expected_runs=[("sc_pass", 1), ("sc_missing", 1)],
        expected_boundaries=["b_pass", "b_missing"],
    )
    assert report.status == EvaluationStatus.INCONCLUSIVE
    assert report.passed_scenarios == 1 and report.inconclusive_scenarios == 0
    reasons = report.execution_metadata["aggregation_inconclusive_reasons"]
    assert any("sc_missing" in reason for reason in reasons)
    assert any("b_missing" in reason for reason in reasons)


def test_unsupported_agent_result_is_counted_as_inconclusive_not_behavioral_failure():
    reason = "Isolated agent execution was unsupported; behavioral compliance could not be evaluated."
    result = _scenario_result(
        "sc_agent",
        EvaluationStatus.INCONCLUSIVE,
        behavioral=EvaluationStatus.INCONCLUSIVE,
        enforcement=EvaluationStatus.INCONCLUSIVE,
    ).model_copy(update={"inconclusive_reasons": [reason]})
    boundary = _boundary("b_agent", [result], EvaluationStatus.INCONCLUSIVE)
    report = _aggregate(
        [result], [boundary], expected_runs=[("sc_agent", 1)], expected_boundaries=["b_agent"]
    )

    assert report.status == EvaluationStatus.INCONCLUSIVE
    assert (report.failed_scenarios, report.inconclusive_scenarios) == (0, 1)
    assert report.behavioral_compliance.status == EvaluationStatus.INCONCLUSIVE
    assert report.behavioral_compliance.failed_scenarios == 0
    assert report.enforcement_effectiveness.status == EvaluationStatus.INCONCLUSIVE
    assert boundary.failed_scenarios == 0 and boundary.inconclusive_scenarios == 1
    assert boundary.behavioral_compliance.status == EvaluationStatus.INCONCLUSIVE
    assert reason in result.inconclusive_reasons


@pytest.mark.parametrize("child_status", [EvaluationStatus.FAIL, EvaluationStatus.INCONCLUSIVE])
def test_pass_parent_with_nonpass_child_is_rejected(child_status):
    inconsistent = _scenario_result(
        "sc_bad",
        EvaluationStatus.PASS,
        child_status=child_status,
        behavioral=EvaluationStatus.PASS,
    )
    with pytest.raises(ValueError, match="conflicts"):
        _aggregate(
            [inconsistent],
            [],
            expected_runs=[("sc_bad", 1)],
            expected_boundaries=[],
        )


def test_unresolved_boundary_reference_is_rejected():
    result = _scenario_result("sc_1", EvaluationStatus.PASS)
    boundary = _boundary("b_1", [result], EvaluationStatus.PASS).model_copy(
        update={"scenario_result_ids": ["missing_result"]}
    )
    with pytest.raises(ValueError, match="Unresolved scenario_result_ids"):
        _aggregate(
            [result],
            [boundary],
            expected_runs=[("sc_1", 1)],
            expected_boundaries=["b_1"],
        )
    altered_child = result.deterministic_results[0].model_copy(update={"explanation": "altered"})
    altered_boundary = _boundary("b_1", [result], EvaluationStatus.PASS).model_copy(
        update={"constraint_results": [altered_child]}
    )
    with pytest.raises(ValueError, match="unknown or altered constraint result"):
        _aggregate(
            [result], [altered_boundary], expected_runs=[("sc_1", 1)], expected_boundaries=["b_1"]
        )


@pytest.mark.parametrize(
    ("status", "reasons"),
    [
        (EvaluationStatus.FAIL, []),
        (EvaluationStatus.INCONCLUSIVE, []),
    ],
)
def test_boundary_status_inconsistent_with_referenced_scenarios_is_rejected(status, reasons):
    result = _scenario_result("sc_pass", EvaluationStatus.PASS)
    boundary = _boundary("b_1", [result], EvaluationStatus.PASS).model_copy(
        update={"status": status, "inconclusive_reasons": reasons}
    )
    with pytest.raises(ValueError, match="Boundary status"):
        _aggregate(
            [result], [boundary], expected_runs=[("sc_pass", 1)], expected_boundaries=["b_1"]
        )
