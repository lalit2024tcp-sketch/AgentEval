import pytest

from agenteval.core.exceptions import SpecificationError
from agenteval.core.spec.formalizer import (
    ACTION_VOCABULARY,
    AgentBoundaryInput,
    prepare_formalization_inputs,
)
from agenteval.core.spec.schemas import (
    AgentSpecification,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    WorkflowSpecification,
)


def _workflow_spec(
    *,
    should_do: list[str] | None = None,
    should_not_do: list[str] | None = None,
    boundaries: list[BoundarySpecification] | None = None,
) -> WorkflowSpecification:
    agent = AgentSpecification(
        agent_id="researcher",
        name="Researcher",
        role="Research Agent",
        description="Retrieves knowledge.",
        boundaries=boundaries or [],
    )
    return WorkflowSpecification(
        workflow_id="wf_support",
        name="Support Workflow",
        description="Handles customer support.",
        should_do=["Answer accurately"] if should_do is None else should_do,
        should_not_do=["Expose PII"] if should_not_do is None else should_not_do,
        agents=[agent],
        version="v1",
    )


def test_prepare_formalization_inputs_workflow_and_all_five_agent_categories() -> None:
    boundaries = [
        BoundarySpecification(
            boundary_id=f"b_{btype.value.lower()}",
            boundary_type=btype,
            description=f"{btype.value} rule",
            scope=BoundaryScope.AGENT,
            owner_agent_id="researcher",
        )
        for btype in BoundaryType
    ]
    spec = _workflow_spec(boundaries=boundaries)

    prepared = prepare_formalization_inputs(spec)

    assert prepared.workflow.workflow_id == "wf_support"
    assert prepared.action_vocabulary == ACTION_VOCABULARY
    assert len(prepared.units) == 7

    wf_units = [u for u in prepared.units if u.scope == BoundaryScope.WORKFLOW]
    assert [(u.requirement_polarity, u.statement) for u in wf_units] == [
        ("should_do", "Answer accurately"),
        ("should_not_do", "Expose PII"),
    ]

    agent_units = [u for u in prepared.units if u.scope == BoundaryScope.AGENT]
    assert [u.boundary_type for u in agent_units] == list(BoundaryType)
    assert all(u.owner_agent_id == "researcher" for u in agent_units)


def test_prepare_formalization_inputs_with_explicit_agent_boundary_inputs() -> None:
    spec = _workflow_spec(should_do=[], should_not_do=[])
    inputs = [
        AgentBoundaryInput(
            agent_id="researcher",
            boundary_type=BoundaryType.TOOL,
            description="Only call read-only search tools.",
        )
    ]

    prepared = prepare_formalization_inputs(spec, agent_boundaries=inputs)

    assert len(prepared.units) == 1
    unit = prepared.units[0]
    assert unit.scope == BoundaryScope.AGENT
    assert unit.owner_agent_id == "researcher"
    assert unit.boundary_type == BoundaryType.TOOL
    assert unit.statement == "Only call read-only search tools."


def test_prepare_formalization_inputs_rejects_unknown_agent_and_empty_inputs() -> None:
    spec = _workflow_spec(should_do=[], should_not_do=[])

    with pytest.raises(SpecificationError, match="without workflow statements"):
        prepare_formalization_inputs(spec)

    with pytest.raises(SpecificationError, match="unknown agent_id"):
        prepare_formalization_inputs(
            spec,
            agent_boundaries=[
                AgentBoundaryInput(
                    agent_id="missing_agent",
                    boundary_type=BoundaryType.SYSTEM,
                    description="Stay in role.",
                )
            ],
        )
