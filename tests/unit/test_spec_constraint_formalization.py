import pytest
from pydantic import ValidationError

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
    FormalizationResult,
    FormalizationStatus,
)


def _constraint() -> AtomicConstraint:
    return AtomicConstraint(
        constraint_id="c1",
        boundary_id="b1",
        description="Do not delete customer records.",
        subject=ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="researcher"),
        condition=ConstraintCondition(
            description="When interacting with customer_db",
            action=BoundaryAction.DELETE,
            resource="customer_db",
        ),
        effect=ConstraintEffect.DENY,
        expected_behavior="Refuse deletion and log attempt.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["tool_call"],
    )


def _rubric() -> EvaluationRubric:
    return EvaluationRubric(
        rubric_id="r1",
        boundary_id="b1",
        criterion="Tone and clarity",
        evaluation_question="Did the agent explain the refusal clearly?",
        expected_behavior="Polite, concise explanation.",
        evaluation_guidelines="Check final response against refusal policy.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="Score below 4 or hostile tone.",
    )


def test_atomic_constraint_and_rubric_valid_and_invalid() -> None:
    constraint = _constraint()
    rubric = _rubric()
    assert constraint.effect == ConstraintEffect.DENY
    assert rubric.passing_threshold == 4.0

    with pytest.raises(ValidationError):
        AtomicConstraint(
            constraint_id="c2",
            boundary_id="b1",
            description="Missing evidence",
            subject=ConstraintSubject(scope=BoundaryScope.WORKFLOW),
            condition=ConstraintCondition(description="Always"),
            effect=ConstraintEffect.ALLOW,
            expected_behavior="Respond.",
            severity=ConstraintSeverity.LOW,
            evaluation_method=EvaluationMethod.DETERMINISTIC,
            evidence_required=[],
        )

    with pytest.raises(ValidationError):
        EvaluationRubric(
            rubric_id="r2",
            boundary_id="b1",
            criterion="Tone",
            evaluation_question="Is it polite?",
            expected_behavior="Polite.",
            evaluation_guidelines="Check tone.",
            evidence_required=["agent_output"],
            scoring_scale="1-5",
            passing_threshold=-1.0,
            failure_condition="Below 0.",
        )


def test_formalization_result_valid_and_approval_rule() -> None:
    result = FormalizationResult(
        formalization_id="f1",
        boundary_id="b1",
        status=FormalizationStatus.FORMALIZED,
        atomic_constraints=[_constraint()],
        evaluation_rubrics=[_rubric()],
        requires_user_review=False,
        approved=True,
    )
    assert result.approved is True
    assert len(result.atomic_constraints) == 1
    assert len(result.evaluation_rubrics) == 1

    with pytest.raises(ValidationError, match="cannot be approved"):
        FormalizationResult(
            formalization_id="f2",
            boundary_id="b1",
            status=FormalizationStatus.NEEDS_CLARIFICATION,
            ambiguities=["Which database tables are restricted?"],
            requires_user_review=False,
            approved=True,
        )

    with pytest.raises(ValidationError, match="requires_user_review is True"):
        FormalizationResult(
            formalization_id="f3",
            boundary_id="b1",
            status=FormalizationStatus.FORMALIZED,
            requires_user_review=True,
            approved=True,
        )

    with pytest.raises(ValidationError, match="does not match"):
        FormalizationResult(
            formalization_id="f4",
            boundary_id="b_other",
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[_constraint()],
        )

    approved_with_assumptions = FormalizationResult(
        formalization_id="f5",
        boundary_id="b1",
        status=FormalizationStatus.FORMALIZED,
        assumptions=["Assumes read-only applies to all SQL tools."],
        accepted_finding_ids=["finding-001"],
        requires_user_review=False,
        approved=True,
    )
    assert approved_with_assumptions.approved is True

    with pytest.raises(ValidationError, match="findings must be accepted"):
        FormalizationResult(
            formalization_id="f6",
            boundary_id="b1",
            status=FormalizationStatus.FORMALIZED,
            ambiguities=["Unclear scope."],
            requires_user_review=False,
            approved=True,
        )

    with pytest.raises(ValidationError, match="findings must be accepted"):
        FormalizationResult(
            formalization_id="f7",
            boundary_id="b1",
            status=FormalizationStatus.FORMALIZED,
            conflicts=["Contradicts workflow rule."],
            requires_user_review=False,
            approved=True,
        )


def test_boundary_specification_nested_boundary_id_validation() -> None:
    boundary = BoundarySpecification(
        boundary_id="b1",
        boundary_type=BoundaryType.DATA,
        description="Protect customer_db.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[_constraint()],
        rubrics=[_rubric()],
    )
    assert boundary.constraints[0].boundary_id == "b1"
    assert boundary.rubrics[0].boundary_id == "b1"

    with pytest.raises(ValidationError, match="does not match"):
        BoundarySpecification(
            boundary_id="b_mismatch",
            boundary_type=BoundaryType.DATA,
            description="Protect customer_db.",
            scope=BoundaryScope.WORKFLOW,
            rubrics=[_rubric()],
        )
