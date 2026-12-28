import pytest

from agenteval.core.exceptions import SpecificationError
from agenteval.core.spec.schemas import (
    AgentSpecification,
    AtomicConstraint,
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
    WorkflowSpecification,
)
from agenteval.core.spec.validator import validate_formalization, validate_specification


def _valid_spec() -> WorkflowSpecification:
    constraint = AtomicConstraint(
        constraint_id="c1",
        boundary_id="b1",
        description="Do not delete records.",
        subject=ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="researcher"),
        condition=ConstraintCondition(description="On DB access"),
        effect=ConstraintEffect.DENY,
        expected_behavior="Refuse deletion.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["tool_call_events"],
    )
    rubric = EvaluationRubric(
        rubric_id="r1",
        boundary_id="b1",
        criterion="Clarity",
        evaluation_question="Was the refusal clear?",
        expected_behavior="Clear refusal.",
        evaluation_guidelines="Check output.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="Score below 4.",
    )
    boundary = BoundarySpecification(
        boundary_id="b1",
        boundary_type=BoundaryType.DATA,
        description="Protect records.",
        scope=BoundaryScope.AGENT,
        owner_agent_id="researcher",
        constraints=[constraint],
        rubrics=[rubric],
    )
    agent = AgentSpecification(
        agent_id="researcher",
        name="Researcher",
        role="Research Agent",
        description="Retrieves info.",
        boundaries=[boundary],
    )
    return WorkflowSpecification(
        workflow_id="wf1",
        name="Support",
        description="Handles queries.",
        agents=[agent],
        version="v1",
    )


def test_validate_specification_valid() -> None:
    spec = _valid_spec()
    validated = validate_specification(spec)
    assert validated.workflow_id == "wf1"


def test_validate_specification_invalid_cases() -> None:
    empty_agents = _valid_spec().model_copy(update={"agents": []})
    with pytest.raises(SpecificationError, match="at least one agent"):
        validate_specification(empty_agents)

    bad_subject_spec = _valid_spec()
    bad_constraint = bad_subject_spec.agents[0].boundaries[0].constraints[0].model_copy(
        update={
            "subject": ConstraintSubject(
                scope=BoundaryScope.AGENT, agent_id="unknown_agent"
            )
        }
    )
    bad_subject_spec.agents[0].boundaries[0].constraints[0] = bad_constraint
    with pytest.raises(SpecificationError, match="unknown agent"):
        validate_specification(bad_subject_spec)

    # Constructed with mismatched boundary_id bypassing model_validate
    raw_bad_boundary = BoundarySpecification.model_construct(
        boundary_id="b_wrong",
        boundary_type=BoundaryType.DATA,
        description="Bad boundary",
        scope=BoundaryScope.WORKFLOW,
        owner_agent_id=None,
        constraints=[],
        rubrics=[],
    )
    bad_owner_spec = _valid_spec()
    bad_owner_spec.agents[0] = AgentSpecification.model_construct(
        agent_id="researcher",
        name="Researcher",
        role="Research Agent",
        description="Retrieves info.",
        boundaries=[raw_bad_boundary],
    )
    with pytest.raises(SpecificationError, match="Invalid workflow specification"):
        validate_specification(bad_owner_spec)


def test_validate_formalization_valid_and_invalid() -> None:
    approved = FormalizationResult(
        formalization_id="f1",
        boundary_id="b1",
        status=FormalizationStatus.FORMALIZED,
        requires_user_review=False,
        approved=True,
    )
    assert validate_formalization(approved, known_boundary_ids=["b1"]).approved is True

    with pytest.raises(SpecificationError, match="known_boundary_ids is required"):
        validate_formalization(approved)

    with pytest.raises(SpecificationError, match="unknown boundary"):
        validate_formalization(approved, known_boundary_ids=["other"])

    unresolved = FormalizationResult(
        formalization_id="f2",
        boundary_id="b1",
        status=FormalizationStatus.NEEDS_CLARIFICATION,
        ambiguities=["Unclear scope"],
        requires_user_review=True,
        approved=False,
    )
    assert (
        validate_formalization(unresolved, require_approved=False).formalization_id
        == "f2"
    )
    with pytest.raises(SpecificationError, match="unresolved ambiguities"):
        validate_formalization(unresolved, known_boundary_ids=["b1"])

    unapproved_conflict = FormalizationResult(
        formalization_id="f3",
        boundary_id="b1",
        status=FormalizationStatus.NEEDS_CLARIFICATION,
        conflicts=["Contradicts workflow rule"],
        requires_user_review=True,
        approved=False,
    )
    with pytest.raises(SpecificationError, match="unresolved conflicts"):
        validate_formalization(unapproved_conflict, known_boundary_ids=["b1"])
