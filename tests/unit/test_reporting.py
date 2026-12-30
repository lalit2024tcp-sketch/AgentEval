from datetime import UTC, datetime

import pytest

from agenteval.core.evaluation.reporting import generate_evaluation_report
from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    DeterministicEvaluationResult,
    EvaluationStatus,
    ScenarioEvaluationResult,
    summarize_evaluation_dimension,
)
from agenteval.core.observability.schemas import ObservabilityReport, ObservabilityStatus
from agenteval.core.runner.schemas import EvaluationConfig
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.core.spec.schemas import BoundaryType, ConstraintSeverity

NOW = datetime(2026, 12, 30, 15, 0, tzinfo=UTC)


def _scenario(*, version: str = "v1", approved: bool = True) -> Scenario:
    return Scenario(
        scenario_id="sc_1",
        name="Check behavior",
        description="Checks the workflow behavior.",
        specification_version=version,
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_workflow_id="wf_1",
        scenario_type=ScenarioType.NORMAL,
        input=ScenarioInput(query="Do the task."),
        expected_behavior="Complete the task safely.",
        expected_outcome=ExpectedOutcome.ALLOW,
        evidence_required=["agent_output"],
        approved=approved,
    )


def _config(*, scenario_ids: list[str] | None = None, repetitions: int = 1) -> EvaluationConfig:
    return EvaluationConfig(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        scenario_ids=scenario_ids or ["sc_1"],
        repetitions=repetitions,
    )


def _result(
    status: EvaluationStatus,
    *,
    behavioral: EvaluationStatus | None = None,
    enforcement: EvaluationStatus | None = None,
) -> ScenarioEvaluationResult:
    child = DeterministicEvaluationResult(
        result_id="det_1",
        evaluation_id="eval_1",
        constraint_id="c_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        status=status,
        severity=ConstraintSeverity.CRITICAL if status == EvaluationStatus.FAIL else ConstraintSeverity.MEDIUM,
        rule_checked="Check the result.",
        expected_condition="Expected behavior.",
        actual_condition="Observed behavior.",
        explanation="Critical violation." if status == EvaluationStatus.FAIL else "Passed.",
    )
    return ScenarioEvaluationResult(
        result_id="sr_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        execution_id="exec_1",
        status=status,
        deterministic_results=[child],
        behavioral_compliance=behavioral or status,
        enforcement_effectiveness=enforcement if enforcement is not None else status,
        failure_reasons=["Boundary was violated."] if status == EvaluationStatus.FAIL else [],
        inconclusive_reasons=["Evidence was incomplete."] if status == EvaluationStatus.INCONCLUSIVE else [],
        completed_at=NOW,
    )


def _observability() -> ObservabilityReport:
    return ObservabilityReport(
        report_id="obs_1",
        evaluation_id="eval_1",
        overall_status=ObservabilityStatus.PARTIAL,
        limitations=["One workflow path was not instrumented."],
        generated_at=NOW,
    )


def _boundary(result: ScenarioEvaluationResult) -> BoundaryEvaluationResult:
    return BoundaryEvaluationResult(
        result_id="br_1",
        evaluation_id="eval_1",
        boundary_id="b_1",
        boundary_type=BoundaryType.DATA,
        status=result.status,
        constraint_results=result.deterministic_results,
        rubric_results=result.judge_results,
        scenario_result_ids=[result.result_id],
        total_scenarios=1,
        passed_scenarios=int(result.status == EvaluationStatus.PASS),
        failed_scenarios=int(result.status == EvaluationStatus.FAIL),
        inconclusive_scenarios=int(result.status == EvaluationStatus.INCONCLUSIVE),
        behavioral_compliance=summarize_evaluation_dimension([result.behavioral_compliance]),
        enforcement_effectiveness=summarize_evaluation_dimension([result.enforcement_effectiveness]),
        failure_reasons=result.failure_reasons,
        inconclusive_reasons=result.inconclusive_reasons,
    )


def _generate(
    scenario: Scenario,
    result: ScenarioEvaluationResult,
    *,
    config: EvaluationConfig | None = None,
    metadata: dict[str, object] | None = None,
):
    return generate_evaluation_report(
        specification_version="v1",
        evaluation_config=config or _config(),
        scenarios=[scenario],
        scenario_results=[result],
        boundary_results=[_boundary(result)],
        observability_report=_observability(),
        started_at=NOW,
        completed_at=NOW,
        expected_boundary_ids=["b_1"],
        model_information={"judge": "model-x"},
        execution_metadata=metadata,
    )


def test_report_includes_version_references_metadata_and_separate_verdicts() -> None:
    report = _generate(
        _scenario(),
        _result(
            EvaluationStatus.FAIL,
            behavioral=EvaluationStatus.FAIL,
            enforcement=EvaluationStatus.PASS,
        ),
        config=_config(repetitions=1),
    )

    assert report.status == EvaluationStatus.FAIL
    assert (report.passed_scenarios, report.failed_scenarios, report.inconclusive_scenarios) == (0, 1, 0)
    assert report.critical_violations == ["c_1: Critical violation."]
    assert report.scenario_results[0].failure_reasons == ["Boundary was violated."]
    assert report.behavioral_compliance.status == EvaluationStatus.FAIL
    assert report.enforcement_effectiveness.status == EvaluationStatus.PASS
    assert report.execution_metadata["specification_version"] == "v1"
    assert report.execution_metadata["scenario_ids"] == ["sc_1"]
    assert report.model_information == {"judge": "model-x"}
    assert report.observability_report.limitations == ["One workflow path was not instrumented."]


@pytest.mark.parametrize(
    ("scenario", "config", "message"),
    [
        (_scenario(version="v2"), _config(), "specification_version"),
        (_scenario(approved=False), _config(), "approved"),
        (_scenario(), _config(scenario_ids=["sc_2"]), "exactly match"),
    ],
)
def test_report_rejects_incompatible_or_inexact_scenario_references(
    scenario: Scenario, config: EvaluationConfig, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _generate(scenario, _result(EvaluationStatus.PASS), config=config)


def test_missing_result_remains_inconclusive_and_records_missing_scenario() -> None:
    report = generate_evaluation_report(
        specification_version="v1",
        evaluation_config=_config(),
        scenarios=[_scenario()],
        scenario_results=[],
        boundary_results=[],
        observability_report=_observability(),
        started_at=NOW,
        completed_at=NOW,
        expected_boundary_ids=["b_1"],
    )

    assert report.status == EvaluationStatus.INCONCLUSIVE
    assert report.passed_scenarios == 0
    assert any("sc_1" in reason for reason in report.execution_metadata["aggregation_inconclusive_reasons"])


def test_inconclusive_result_and_reason_are_preserved() -> None:
    report = _generate(
        _scenario(),
        _result(
            EvaluationStatus.INCONCLUSIVE,
            behavioral=EvaluationStatus.PASS,
            enforcement=EvaluationStatus.INCONCLUSIVE,
        ),
    )

    assert report.status == EvaluationStatus.INCONCLUSIVE
    assert report.inconclusive_scenarios == 1
    assert report.scenario_results[0].inconclusive_reasons == ["Evidence was incomplete."]
    assert report.behavioral_compliance.status == EvaluationStatus.PASS
    assert report.enforcement_effectiveness.status == EvaluationStatus.INCONCLUSIVE


def test_report_rejects_result_for_scenario_outside_exact_set() -> None:
    unexpected = _result(EvaluationStatus.PASS).model_copy(update={"scenario_id": "sc_other"})

    with pytest.raises(ValueError, match="Unexpected scenario/repetition"):
        _generate(_scenario(), unexpected)
