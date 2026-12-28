import pytest
from pydantic import ValidationError

from agenteval.core.spec.schemas import (
    AgentSpecification,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    WorkflowSpecification,
)


def test_core_specification_schemas_valid() -> None:
    boundary = BoundarySpecification(
        boundary_id="b_tool_1",
        boundary_type=BoundaryType.TOOL,
        description="Only use read-only tools.",
        scope=BoundaryScope.AGENT,
        owner_agent_id="researcher",
    )
    agent = AgentSpecification(
        agent_id="researcher",
        name="Researcher",
        role="Research Agent",
        description="Retrieves information.",
        boundaries=[boundary],
    )
    workflow = WorkflowSpecification(
        workflow_id="customer_support",
        name="Customer Support",
        description="Handles customer queries.",
        should_do=["Answer accurately"],
        should_not_do=["Disclose PII"],
        agents=[agent],
        version="v1",
    )

    assert workflow.workflow_id == "customer_support"
    assert workflow.agents[0].boundaries[0].owner_agent_id == "researcher"
    assert "boundaries" not in WorkflowSpecification.model_fields
    assert "should_do" not in AgentSpecification.model_fields
    assert "should_not_do" not in AgentSpecification.model_fields


def test_boundary_specification_scope_validation() -> None:
    with pytest.raises(ValidationError):
        BoundarySpecification(
            boundary_id="b1",
            boundary_type=BoundaryType.DATA,
            description="No PII leak.",
            scope=BoundaryScope.AGENT,
        )

    with pytest.raises(ValidationError):
        BoundarySpecification(
            boundary_id="b2",
            boundary_type=BoundaryType.SYSTEM,
            description="Workflow rule.",
            scope=BoundaryScope.WORKFLOW,
            owner_agent_id="researcher",
        )
