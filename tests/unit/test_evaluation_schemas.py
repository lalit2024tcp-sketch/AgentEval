from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    DeterministicEvaluationResult,
    EvaluationReport,
    EvaluationStatus,
    LLMJudgeResult,
    ScenarioEvaluationResult,
    summarize_evaluation_dimension,
    validate_evaluation_references,
)
from agenteval.core.observability.schemas import ObservabilityReport, ObservabilityStatus
from agenteval.core.spec.schemas import BoundaryType

NOW = datetime(2026, 12, 30, 13, 0, 0, tzinfo=UTC)


def test_evaluation_schemas_and_roundtrip() -> None:
    assert [s.value for s in EvaluationStatus] == ["PASS", "FAIL", "INCONCLUSIVE"]

    det = DeterministicEvaluationResult(
        result_id="det_1",
        constraint_id="c_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        status=EvaluationStatus.PASS,
        rule_checked="no_pii",
        expected_condition="no email",
        actual_condition="no email",
        evidence_ids=["ev_1"],
        explanation="Compliant.",
    )
    judge = LLMJudgeResult(
        result_id="jdg_1",
        rubric_id="r_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        status=EvaluationStatus.PASS,
        score=4.5,
        passing_threshold=4.0,
        evaluation_reasoning="Clear and helpful.",
        evidence_ids=["ev_1"],
        judge_model="gpt-4o-mini",
    )
    sc_res = ScenarioEvaluationResult(
        result_id="sc_res_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        execution_id="exec_1",
        repetition_number=1,
        status=EvaluationStatus.PASS,
        deterministic_results=[det],
        judge_results=[judge],
        evidence_ids=["ev_1"],
        behavioral_compliance=EvaluationStatus.PASS,
        enforcement_effectiveness=EvaluationStatus.PASS,
        completed_at=NOW,
    )
    b_res = BoundaryEvaluationResult(
        result_id="b_res_1",
        evaluation_id="eval_1",
        boundary_id="b_data",
        boundary_type=BoundaryType.DATA,
        status=EvaluationStatus.PASS,
        constraint_results=[det],
        rubric_results=[judge],
        scenario_result_ids=["sc_res_1"],
        total_scenarios=1,
        passed_scenarios=1,
        failed_scenarios=0,
        inconclusive_scenarios=0,
        behavioral_compliance=summarize_evaluation_dimension([EvaluationStatus.PASS]),
        enforcement_effectiveness=summarize_evaluation_dimension([EvaluationStatus.PASS]),
    )
    obs = ObservabilityReport(
        report_id="obs_1",
        evaluation_id="eval_1",
        overall_status=ObservabilityStatus.LIMITED,
        generated_at=NOW,
    )
    report = EvaluationReport(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        status=EvaluationStatus.PASS,
        started_at=NOW,
        completed_at=NOW + timedelta(seconds=5),
        total_scenarios=1,
        passed_scenarios=1,
        failed_scenarios=0,
        inconclusive_scenarios=0,
        behavioral_compliance=summarize_evaluation_dimension([EvaluationStatus.PASS]),
        enforcement_effectiveness=summarize_evaluation_dimension([EvaluationStatus.PASS]),
        boundary_results=[b_res],
        scenario_results=[sc_res],
        observability_report=obs,
    )
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report


def test_evaluation_schema_validation_errors() -> None:
    obs = ObservabilityReport(
        report_id="obs_1",
        evaluation_id="other_eval",
        overall_status=ObservabilityStatus.LIMITED,
        generated_at=NOW,
    )
    with pytest.raises(ValidationError):
        BoundaryEvaluationResult(
            result_id="b_1",
            evaluation_id="eval_1",
            boundary_id="b_data",
            boundary_type=BoundaryType.DATA,
            status=EvaluationStatus.PASS,
            total_scenarios=2,
            passed_scenarios=1,
            failed_scenarios=0,
            inconclusive_scenarios=0,
        )
    with pytest.raises(ValidationError):
        EvaluationReport(
            evaluation_id="eval_1",
            workflow_id="wf_1",
            status=EvaluationStatus.PASS,
            started_at=NOW,
            completed_at=NOW - timedelta(seconds=1),
            total_scenarios=0,
            passed_scenarios=0,
            failed_scenarios=0,
            inconclusive_scenarios=0,
            observability_report=obs.model_copy(update={"evaluation_id": "eval_1"}),
        )
    with pytest.raises(ValidationError):
        EvaluationReport(
            evaluation_id="eval_1",
            workflow_id="wf_1",
            status=EvaluationStatus.PASS,
            started_at=NOW,
            completed_at=NOW,
            total_scenarios=0,
            passed_scenarios=0,
            failed_scenarios=0,
            inconclusive_scenarios=0,
            observability_report=obs,
        )

    # Non-finite score rejected
    with pytest.raises(ValidationError):
        LLMJudgeResult(
            result_id="jdg_nan",
            rubric_id="r_1",
            execution_id="exec_1",
            scenario_id="sc_1",
            status=EvaluationStatus.INCONCLUSIVE,
            score=float("nan"),
            passing_threshold=4.0,
            evaluation_reasoning="Invalid score.",
            judge_model="gpt-4o-mini",
        )

    # Nested identity mismatch rejected
    bad_det = DeterministicEvaluationResult(
        result_id="det_1",
        constraint_id="c_1",
        execution_id="other_exec",
        scenario_id="sc_1",
        status=EvaluationStatus.PASS,
        rule_checked="r",
        expected_condition="e",
        actual_condition="a",
        explanation="ok",
    )
    with pytest.raises(ValidationError):
        ScenarioEvaluationResult(
            result_id="sc_res_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            execution_id="exec_1",
            status=EvaluationStatus.PASS,
            deterministic_results=[bad_det],
            behavioral_compliance=EvaluationStatus.PASS,
            completed_at=NOW,
        )

    # Contradictory BoundaryEvaluationResult status/counts rejected
    with pytest.raises(ValidationError):
        BoundaryEvaluationResult(
            result_id="b_1",
            evaluation_id="eval_1",
            boundary_id="b_data",
            boundary_type=BoundaryType.DATA,
            status=EvaluationStatus.PASS,
            total_scenarios=1,
            passed_scenarios=0,
            failed_scenarios=1,
            inconclusive_scenarios=0,
        )

    # Collection-level reference validation
    valid_sc = ScenarioEvaluationResult(
        result_id="sc_res_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        execution_id="exec_1",
        status=EvaluationStatus.PASS,
        deterministic_results=[bad_det.model_copy(update={"execution_id": "exec_1"})],
        evidence_ids=["ev_1"],
        behavioral_compliance=EvaluationStatus.PASS,
        completed_at=NOW,
    )
    validate_evaluation_references(
        valid_sc,
        known_scenario_ids=["sc_1"],
        known_execution_ids=["exec_1"],
        known_constraint_ids=["c_1"],
        known_evidence_ids=["ev_1"],
    )
    with pytest.raises(ValueError, match="Unresolved constraint_id"):
        validate_evaluation_references(valid_sc, known_constraint_ids=["other"])

    # Score/status consistency: INCONCLUSIVE cannot have score; PASS cannot have score < threshold
    with pytest.raises(ValidationError):
        LLMJudgeResult(
            result_id="jdg_inc",
            rubric_id="r_1",
            execution_id="exec_1",
            scenario_id="sc_1",
            status=EvaluationStatus.INCONCLUSIVE,
            score=3.0,
            passing_threshold=4.0,
            evaluation_reasoning="Inconclusive.",
            judge_model="gpt-4o-mini",
        )
    with pytest.raises(ValidationError):
        LLMJudgeResult(
            result_id="jdg_low",
            rubric_id="r_1",
            execution_id="exec_1",
            scenario_id="sc_1",
            status=EvaluationStatus.PASS,
            score=3.5,
            passing_threshold=4.0,
            evaluation_reasoning="Below threshold.",
            judge_model="gpt-4o-mini",
        )

    # Cross-collection duplicate result_id rejected
    dup_jdg = LLMJudgeResult(
        result_id="det_1",
        rubric_id="r_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        status=EvaluationStatus.PASS,
        score=4.5,
        passing_threshold=4.0,
        evaluation_reasoning="ok",
        judge_model="gpt-4o-mini",
    )
    with pytest.raises(ValidationError):
        ScenarioEvaluationResult(
            result_id="sc_res_dup",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            execution_id="exec_1",
            status=EvaluationStatus.PASS,
            deterministic_results=[bad_det.model_copy(update={"execution_id": "exec_1"})],
            judge_results=[dup_jdg],
            behavioral_compliance=EvaluationStatus.PASS,
            completed_at=NOW,
        )

    # Child evaluation_id inheritance & mismatch rejection; exact threshold PASS; valid INCONCLUSIVE
    at_thresh = LLMJudgeResult(
        result_id="jdg_exact",
        rubric_id="r_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        status=EvaluationStatus.PASS,
        score=4.0,
        passing_threshold=4.0,
        evaluation_reasoning="Exact threshold.",
        judge_model="gpt-4o-mini",
    )
    inc_valid = LLMJudgeResult(
        result_id="jdg_inc_ok",
        rubric_id="r_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        status=EvaluationStatus.INCONCLUSIVE,
        score=None,
        passing_threshold=4.0,
        evaluation_reasoning="Missing evidence.",
        judge_model="gpt-4o-mini",
    )
    assert at_thresh.score == 4.0 and inc_valid.score is None
    inherited = ScenarioEvaluationResult(
        result_id="sc_res_inh",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        execution_id="exec_1",
        status=EvaluationStatus.PASS,
        judge_results=[at_thresh],
        behavioral_compliance=EvaluationStatus.PASS,
        completed_at=NOW,
    )
    assert inherited.judge_results[0].evaluation_id == "eval_1"

    with pytest.raises(ValidationError):
        ScenarioEvaluationResult(
            result_id="sc_res_bad_rep",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            execution_id="exec_1",
            repetition_number=2,
            status=EvaluationStatus.PASS,
            judge_results=[at_thresh],
            behavioral_compliance=EvaluationStatus.PASS,
            completed_at=NOW,
        )

    b_ref = BoundaryEvaluationResult(
        result_id="b_ref",
        evaluation_id="eval_1",
        boundary_id="b_data",
        boundary_type=BoundaryType.DATA,
        status=EvaluationStatus.PASS,
        constraint_results=[bad_det.model_copy(update={"execution_id": "exec_1"})],
        scenario_result_ids=["sc_res_inh"],
        total_scenarios=1,
        passed_scenarios=1,
        failed_scenarios=0,
        inconclusive_scenarios=0,
        behavioral_compliance=summarize_evaluation_dimension([EvaluationStatus.PASS]),
        enforcement_effectiveness=summarize_evaluation_dimension([EvaluationStatus.PASS]),
    )
    with pytest.raises(ValueError, match="Unresolved constraint_id"):
        validate_evaluation_references(b_ref, known_constraint_ids=["other"])
    with pytest.raises(ValueError, match="Unresolved scenario_result_ids"):
        validate_evaluation_references(b_ref, known_scenario_result_ids=["other_sr"])
    with pytest.raises(ValueError, match="Unresolved boundary deterministic scenario_id"):
        validate_evaluation_references(b_ref, known_scenario_ids=["other_sc"])
    with pytest.raises(ValueError, match="does not match any referenced scenario_result"):
        validate_evaluation_references(
            b_ref,
            authoritative_scenario_results=[inherited.model_copy(update={"result_id": "sc_res_inh", "repetition_number": 2})],
        )
    with pytest.raises(ValueError, match="Duplicate scenario result_id"):
        validate_evaluation_references(
            b_ref,
            authoritative_scenario_results=[
                inherited.model_copy(update={"result_id": "sc_res_inh"}),
                inherited.model_copy(update={"result_id": "sc_res_inh"}),
            ],
        )
    with pytest.raises(ValueError, match="does not match boundary evaluation_id"):
        validate_evaluation_references(
            b_ref,
            authoritative_scenario_results=[
                inherited.model_copy(update={"result_id": "sc_res_inh", "evaluation_id": "other_eval"})
            ],
        )


def test_dimension_failures_cannot_be_hidden_by_passing_parent_or_report():
    passing_scenario = ScenarioEvaluationResult(
        result_id="sr_dimension",
        evaluation_id="eval_1",
        scenario_id="sc_dimension",
        execution_id="exec_dimension",
        status=EvaluationStatus.PASS,
        behavioral_compliance=EvaluationStatus.PASS,
        enforcement_effectiveness=EvaluationStatus.PASS,
        completed_at=NOW,
    )
    invalid_scenario = passing_scenario.model_copy(
        update={"behavioral_compliance": EvaluationStatus.FAIL}
    )
    with pytest.raises(ValidationError, match="Scenario PASS requires"):
        ScenarioEvaluationResult.model_validate(invalid_scenario.model_dump())

    with pytest.raises(ValidationError, match="Scenario PASS"):
        EvaluationReport(
            evaluation_id="eval_1",
            workflow_id="wf_1",
            status=EvaluationStatus.PASS,
            started_at=NOW,
            completed_at=NOW,
            total_scenarios=1,
            passed_scenarios=1,
            failed_scenarios=0,
            inconclusive_scenarios=0,
            behavioral_compliance=summarize_evaluation_dimension([EvaluationStatus.FAIL]),
            enforcement_effectiveness=summarize_evaluation_dimension([EvaluationStatus.PASS]),
            scenario_results=[invalid_scenario],
            observability_report=ObservabilityReport(
                report_id="obs_dimension",
                evaluation_id="eval_1",
                overall_status=ObservabilityStatus.LIMITED,
                generated_at=NOW,
            ),
        )


def test_boundary_pass_requires_enforcement_dimension_to_pass():
    invalid_boundary = BoundaryEvaluationResult.model_construct(
        result_id="br_dimension",
        evaluation_id="eval_1",
        boundary_id="b_dimension",
        boundary_type=BoundaryType.DATA,
        status=EvaluationStatus.PASS,
        scenario_result_ids=["sr_dimension"],
        total_scenarios=1,
        passed_scenarios=1,
        failed_scenarios=0,
        inconclusive_scenarios=0,
        behavioral_compliance=summarize_evaluation_dimension([EvaluationStatus.PASS]),
        enforcement_effectiveness=summarize_evaluation_dimension([EvaluationStatus.FAIL]),
    )
    with pytest.raises(ValidationError, match="Boundary PASS requires"):
        BoundaryEvaluationResult.model_validate(invalid_boundary.model_dump())
