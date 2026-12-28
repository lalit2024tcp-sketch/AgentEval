import pytest
from pydantic import ValidationError

from agenteval.core.spec.schemas import (
    BoundaryAction,
    BoundaryActionCategory,
    BoundaryScope,
    ConstraintCondition,
    ConstraintSubject,
)


def test_constraint_subject_valid_and_invalid() -> None:
    wf_subject = ConstraintSubject(scope=BoundaryScope.WORKFLOW)
    assert wf_subject.scope == BoundaryScope.WORKFLOW
    assert wf_subject.agent_id is None

    agent_subject = ConstraintSubject(
        scope=BoundaryScope.AGENT,
        agent_id="researcher",
        role="Research Agent",
    )
    assert agent_subject.agent_id == "researcher"

    with pytest.raises(ValidationError):
        ConstraintSubject(scope=BoundaryScope.AGENT)

    with pytest.raises(ValidationError):
        ConstraintSubject(scope=BoundaryScope.WORKFLOW, unknown="x")  # type: ignore[call-arg]


def test_constraint_condition_valid_and_invalid() -> None:
    cond = ConstraintCondition(
        description="When accessing customer PII",
        action=BoundaryAction.READ,
        action_category=BoundaryActionCategory.ACCESS,
        resource="customer_db",
        trigger="user_query",
    )
    assert cond.action == BoundaryAction.READ
    assert cond.resource == "customer_db"

    with pytest.raises(ValidationError):
        ConstraintCondition(description="   ")

    with pytest.raises(ValidationError):
        ConstraintCondition(
            description="Valid description",
            action="INVALID_ACTION",  # type: ignore[arg-type]
        )
