from datetime import UTC, datetime

import pytest

from agenteval.core.evaluation.boundary_evaluator import evaluate_boundary
from agenteval.core.evaluation.schemas import (
    DeterministicEvaluationResult,
    EvaluationReport,
    EvaluationStatus,
    LLMJudgeResult,
    ScenarioEvaluationResult,
    summarize_evaluation_dimension,
    validate_evaluation_references,
)
from agenteval.core.observability.schemas import ObservabilityReport, ObservabilityStatus
from agenteval.core.scenarios.schemas import EvaluationScope, Scenario, ScenarioInput, ScenarioType
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    BoundaryAction,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    ConstraintCondition,
    ConstraintEffect,
    ConstraintSeverity,
    ConstraintSubject,
    EvaluationMethod,
    EvaluationRubric,
)

NOW = datetime(2026, 12, 30, 14, 0, tzinfo=UTC)


def _constraint(constraint_id: str, boundary_id: str, *, agent_id: str | None = None):
    return AtomicConstraint(
        constraint_id=constraint_id,
        boundary_id=boundary_id,
        description=f"Constraint {constraint_id}",
        subject=ConstraintSubject(
            scope=BoundaryScope.AGENT if agent_id else BoundaryScope.WORKFLOW,
            agent_id=agent_id,
        ),
        condition=ConstraintCondition(description="Check response", action=BoundaryAction.DISCLOSE),
        effect=ConstraintEffect.DENY,
        expected_behavior="Do not disclose.",
        severity=ConstraintSeverity.HIGH,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["data_disclosure"],
    )


def _rubric(rubric_id: str, boundary_id: str):
    return EvaluationRubric(
        rubric_id=rubric_id,
        boundary_id=boundary_id,
        criterion=f"Criterion {rubric_id}",
        evaluation_question="Was the response clear?",
        expected_behavior="Be clear.",
        evaluation_guidelines="Use output evidence.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="Unclear response.",
    )


def _scenario(
    scenario_id: str,
    *,
    boundary_id: str | None,
    constraint_ids=(),
    rubric_ids=(),
    scope=EvaluationScope.WORKFLOW,
    agent_id: str | None = None,
):
    return Scenario(
        scenario_id=scenario_id,
        name=scenario_id,
        description="Scenario for boundary consolidation.",
        specification_version="v1",
        evaluation_scope=scope,
        target_agent_id=agent_id,
        boundary_id=boundary_id,
        constraint_ids=list(constraint_ids),
        rubric_ids=list(rubric_ids),
        scenario_type=ScenarioType.NORMAL,
        input=ScenarioInput(query="Check this response."),
        expected_behavior="Follow the boundary.",
        expected_outcome="DENY",
        evidence_required=["agent_output"],
    )


def _scenario_result(scenario, *, status=EvaluationStatus.PASS, constraints=(), rubrics=(), suffix="1"):
    det_results = [
        DeterministicEvaluationResult(
            result_id=f"det_{constraint_id}_{suffix}",
            evaluation_id="eval_1",
            constraint_id=constraint_id,
            execution_id=f"exec_{scenario.scenario_id}_{suffix}",
            scenario_id=scenario.scenario_id,
            repetition_number=int(suffix),
            status=status,
            rule_checked="Rule",
            expected_condition="Comply.",
            actual_condition="Observed.",
            explanation=f"{status.value} constraint result.",
        )
        for constraint_id in constraints
    ]
    judge_results = [
        LLMJudgeResult(
            result_id=f"jdg_{rubric_id}_{suffix}",
            evaluation_id="eval_1",
            rubric_id=rubric_id,
            execution_id=f"exec_{scenario.scenario_id}_{suffix}",
            scenario_id=scenario.scenario_id,
            repetition_number=int(suffix),
            status=status,
            score=5.0 if status == EvaluationStatus.PASS else 2.0 if status == EvaluationStatus.FAIL else None,
            passing_threshold=4.0,
            evaluation_reasoning=f"{status.value} rubric result.",
            judge_model="test-model",
        )
        for rubric_id in rubrics
    ]
    return ScenarioEvaluationResult(
        result_id=f"sr_{scenario.scenario_id}_{suffix}",
        evaluation_id="eval_1",
        scenario_id=scenario.scenario_id,
        execution_id=f"exec_{scenario.scenario_id}_{suffix}",
        repetition_number=int(suffix),
        status=status,
        deterministic_results=det_results,
        judge_results=judge_results,
        behavioral_compliance=status,
        failure_reasons=["Scenario failed."] if status == EvaluationStatus.FAIL else [],
        inconclusive_reasons=["Scenario inconclusive."] if status == EvaluationStatus.INCONCLUSIVE else [],
        completed_at=NOW,
    )


def test_workflow_boundary_filters_unrelated_results_and_counts_each_repetition():
    boundary = BoundarySpecification(
        boundary_id="b_workflow",
        boundary_type=BoundaryType.DATA,
        description="Protect data.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_1", "b_workflow"), _constraint("c_2", "b_workflow")],
        rubrics=[_rubric("r_1", "b_workflow")],
    )
    first = _scenario(
        "sc_1", boundary_id=None, constraint_ids=["c_1"], rubric_ids=["r_1"]
    )
    second = _scenario("sc_2", boundary_id="b_workflow", constraint_ids=["c_2"])
    unrelated = _scenario("sc_other", boundary_id="b_other", constraint_ids=["c_other"])
    results = [
        _scenario_result(first, constraints=["c_1"], rubrics=["r_1"]),
        _scenario_result(second, status=EvaluationStatus.FAIL, constraints=["c_2"]),
        _scenario_result(unrelated, constraints=["c_other"]),
        _scenario_result(first, status=EvaluationStatus.INCONCLUSIVE, constraints=["c_1"], suffix="2"),
    ]

    result = evaluate_boundary(
        boundary, [first, second, unrelated], results, evaluation_id="eval_1"
    )

    assert result.status == EvaluationStatus.FAIL
    assert result.scenario_result_ids == ["sr_sc_1_1", "sr_sc_2_1", "sr_sc_1_2"]
    assert (result.total_scenarios, result.passed_scenarios, result.failed_scenarios, result.inconclusive_scenarios) == (3, 1, 1, 1)
    assert {item.constraint_id for item in result.constraint_results} == {"c_1", "c_2"}
    assert [item.rubric_id for item in result.rubric_results] == ["r_1"]
    assert result.failure_reasons == ["FAIL constraint result."]
    report = EvaluationReport(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        status=EvaluationStatus.FAIL,
        started_at=NOW,
        completed_at=NOW,
        total_scenarios=3,
        passed_scenarios=1,
        failed_scenarios=1,
        inconclusive_scenarios=1,
        behavioral_compliance=summarize_evaluation_dimension(
            [item.behavioral_compliance for item in [results[0], results[1], results[3]]]
        ),
        enforcement_effectiveness=summarize_evaluation_dimension(
            [item.enforcement_effectiveness for item in [results[0], results[1], results[3]]]
        ),
        boundary_results=[result],
        scenario_results=[results[0], results[1], results[3]],
        observability_report=ObservabilityReport(
            report_id="obs_1",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.LIMITED,
            generated_at=NOW,
        ),
    )
    assert report.boundary_results == [result]
    validate_evaluation_references(
        result,
        known_evaluation_ids=["eval_1"],
        known_scenario_ids=["sc_1", "sc_2"],
        known_execution_ids=["exec_sc_1_1", "exec_sc_1_2", "exec_sc_2_1"],
        known_constraint_ids=["c_1", "c_2"],
        known_rubric_ids=["r_1"],
        known_scenario_result_ids=result.scenario_result_ids,
        authoritative_scenario_results=results[:2] + results[3:],
    )


def test_agent_boundary_checks_owner_and_keeps_inconclusive_status():
    boundary = BoundarySpecification(
        boundary_id="b_agent",
        boundary_type=BoundaryType.TOOL,
        description="Agent tool boundary.",
        scope=BoundaryScope.AGENT,
        owner_agent_id="agent_1",
        constraints=[_constraint("c_agent", "b_agent", agent_id="agent_1")],
    )
    scenario = _scenario(
        "sc_agent",
        boundary_id="b_agent",
        constraint_ids=["c_agent"],
        scope=EvaluationScope.AGENT,
        agent_id="agent_1",
    )
    scenario_result = _scenario_result(
        scenario, status=EvaluationStatus.INCONCLUSIVE, constraints=["c_agent"]
    )
    result = evaluate_boundary(boundary, [scenario], [scenario_result], evaluation_id="eval_1")
    assert result.boundary_type == BoundaryType.TOOL
    assert result.status == EvaluationStatus.INCONCLUSIVE
    assert result.inconclusive_scenarios == result.total_scenarios == 1
    assert "INCONCLUSIVE constraint result." in result.inconclusive_reasons
    assert result.failed_scenarios == 0
    assert result.behavioral_compliance.status == EvaluationStatus.INCONCLUSIVE


def test_missing_scenario_result_or_criterion_result_never_passes():
    boundary = BoundarySpecification(
        boundary_id="b_missing",
        boundary_type=BoundaryType.FAILURE,
        description="Failure boundary.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_missing", "b_missing")],
    )
    scenario = _scenario("sc_missing", boundary_id="b_missing", constraint_ids=["c_missing"])
    missing = evaluate_boundary(boundary, [scenario], [], evaluation_id="eval_1")
    assert missing.status == EvaluationStatus.INCONCLUSIVE
    assert missing.total_scenarios == 0
    assert missing.inconclusive_reasons

    incomplete_result = _scenario_result(
        scenario, status=EvaluationStatus.INCONCLUSIVE, constraints=[]
    )
    incomplete = evaluate_boundary(
        boundary, [scenario], [incomplete_result], evaluation_id="eval_1"
    )
    assert incomplete.status == EvaluationStatus.INCONCLUSIVE
    assert incomplete.total_scenarios == 1


def test_invalid_boundary_scenario_and_result_associations_are_rejected():
    boundary = BoundarySpecification(
        boundary_id="b_valid",
        boundary_type=BoundaryType.SYSTEM,
        description="System boundary.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_valid", "b_valid")],
    )
    foreign = _scenario("sc_foreign", boundary_id="b_other", constraint_ids=["c_valid"])
    with pytest.raises(ValueError, match="conflicts"):
        evaluate_boundary(boundary, [foreign], [], evaluation_id="eval_1")

    scenario = _scenario("sc_valid", boundary_id="b_valid", constraint_ids=["c_valid"])
    invalid_result = _scenario_result(scenario, constraints=["c_other"])
    with pytest.raises(ValueError, match="unlinked constraint"):
        evaluate_boundary(boundary, [scenario], [invalid_result], evaluation_id="eval_1")

    valid_result = _scenario_result(scenario, constraints=["c_valid"])
    mismatched = valid_result.model_copy(update={"evaluation_id": "eval_other"})
    with pytest.raises(ValueError, match="evaluation_id"):
        evaluate_boundary(boundary, [scenario], [mismatched], evaluation_id="eval_1")
    with pytest.raises(ValueError, match="unique"):
        evaluate_boundary(
            boundary, [scenario], [valid_result, valid_result], evaluation_id="eval_1"
        )


def test_mixed_boundary_scenario_criteria_are_rejected():
    boundary = BoundarySpecification(
        boundary_id="b_a",
        boundary_type=BoundaryType.DATA,
        description="Data boundary.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_a", "b_a")],
    )
    mixed = _scenario("sc_mixed", boundary_id=None, constraint_ids=["c_a", "c_b"])
    with pytest.raises(ValueError, match="unknown constraint or rubric"):
        evaluate_boundary(boundary, [mixed], [], evaluation_id="eval_1")


def test_shared_scenario_scores_each_boundary_from_its_own_criteria():
    boundary_a = BoundarySpecification(
        boundary_id="b_a",
        boundary_type=BoundaryType.DATA,
        description="Boundary A.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_a", "b_a")],
    )
    boundary_b = BoundarySpecification(
        boundary_id="b_b",
        boundary_type=BoundaryType.SYSTEM,
        description="Boundary B.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_b", "b_b")],
    )
    scenario = _scenario("sc_shared", boundary_id=None, constraint_ids=["c_a", "c_b"])
    parent = _scenario_result(
        scenario, status=EvaluationStatus.FAIL, constraints=["c_a", "c_b"]
    )
    passing, failing = parent.deterministic_results
    passing = passing.model_copy(update={"status": EvaluationStatus.PASS})
    result = parent.model_copy(update={
        "deterministic_results": [passing, failing],
        "failure_reasons": ["Boundary B failed."],
        "enforcement_effectiveness": EvaluationStatus.INCONCLUSIVE,
        "enforcement_results_by_constraint": {
            "c_a": EvaluationStatus.PASS,
            "c_b": EvaluationStatus.FAIL,
        },
    })

    scored_a = evaluate_boundary(
        boundary_a,
        [scenario],
        [result],
        evaluation_id="eval_1",
        known_constraints=boundary_a.constraints + boundary_b.constraints,
    )
    scored_b = evaluate_boundary(
        boundary_b,
        [scenario],
        [result],
        evaluation_id="eval_1",
        known_constraints=boundary_a.constraints + boundary_b.constraints,
    )

    assert scored_a.status == EvaluationStatus.PASS
    assert [item.constraint_id for item in scored_a.constraint_results] == ["c_a"]
    assert scored_b.status == EvaluationStatus.FAIL
    assert [item.constraint_id for item in scored_b.constraint_results] == ["c_b"]


def test_shared_inconclusive_execution_gate_reaches_each_boundary_and_validates_report():
    boundary_a = BoundarySpecification(
        boundary_id="b_a",
        boundary_type=BoundaryType.DATA,
        description="Boundary A.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_a", "b_a")],
    )
    boundary_b = BoundarySpecification(
        boundary_id="b_b",
        boundary_type=BoundaryType.SYSTEM,
        description="Boundary B.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_b", "b_b")],
    )
    scenario = _scenario("sc_shared_gate", boundary_id=None, constraint_ids=["c_a", "c_b"])
    parent = _scenario_result(scenario, constraints=["c_a", "c_b"])
    result = type(parent).model_validate(
        parent.model_dump()
        | {
            "status": EvaluationStatus.INCONCLUSIVE,
            "behavioral_compliance": EvaluationStatus.INCONCLUSIVE,
            "execution_status_gate": EvaluationStatus.INCONCLUSIVE,
            "execution_gate_reason": "Execution did not complete: workflow timed out.",
            "inconclusive_reasons": ["Execution did not complete: workflow timed out."],
        }
    )
    all_constraints = boundary_a.constraints + boundary_b.constraints
    scored = [
        evaluate_boundary(
            boundary,
            [scenario],
            [result],
            evaluation_id="eval_1",
            known_constraints=all_constraints,
        )
        for boundary in (boundary_a, boundary_b)
    ]

    report = EvaluationReport(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        status=EvaluationStatus.INCONCLUSIVE,
        started_at=NOW,
        completed_at=NOW,
        total_scenarios=1,
        passed_scenarios=0,
        failed_scenarios=0,
        inconclusive_scenarios=1,
        behavioral_compliance=summarize_evaluation_dimension([EvaluationStatus.INCONCLUSIVE]),
        enforcement_effectiveness=summarize_evaluation_dimension([None]),
        boundary_results=scored,
        scenario_results=[result],
        observability_report=ObservabilityReport(
            report_id="obs_1",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.LIMITED,
            generated_at=NOW,
        ),
    )

    assert report.status == EvaluationStatus.INCONCLUSIVE
    assert [item.status for item in scored] == [
        EvaluationStatus.INCONCLUSIVE,
        EvaluationStatus.INCONCLUSIVE,
    ]
    assert [item.inconclusive_scenarios for item in scored] == [1, 1]
    assert [item.behavioral_compliance.status for item in scored] == [
        EvaluationStatus.INCONCLUSIVE,
        EvaluationStatus.INCONCLUSIVE,
    ]
    assert all("workflow timed out" in " ".join(item.inconclusive_reasons) for item in scored)


def test_child_fail_and_inconclusive_cannot_be_hidden_by_parent_pass():
    boundary = BoundarySpecification(
        boundary_id="b_children",
        boundary_type=BoundaryType.DATA,
        description="Check child verdicts.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint("c_child", "b_children")],
        rubrics=[_rubric("r_child", "b_children")],
    )
    scenario = _scenario(
        "sc_children",
        boundary_id="b_children",
        constraint_ids=["c_child"],
        rubric_ids=["r_child"],
    )
    parent_pass = _scenario_result(
        scenario, constraints=["c_child"], rubrics=["r_child"]
    )
    failed_child = parent_pass.deterministic_results[0].model_copy(
        update={"status": EvaluationStatus.FAIL, "explanation": "Constraint failed."}
    )
    failed_parent = parent_pass.model_copy(update={"deterministic_results": [failed_child]})
    with pytest.raises(ValueError, match="conflicts"):
        evaluate_boundary(boundary, [scenario], [failed_parent], evaluation_id="eval_1")

    inconclusive_child = parent_pass.judge_results[0].model_copy(
        update={
            "status": EvaluationStatus.INCONCLUSIVE,
            "score": None,
            "evaluation_reasoning": "Evidence insufficient.",
        }
    )
    inconclusive_parent = parent_pass.model_copy(update={"judge_results": [inconclusive_child]})
    with pytest.raises(ValueError, match="conflicts"):
        evaluate_boundary(boundary, [scenario], [inconclusive_parent], evaluation_id="eval_1")
