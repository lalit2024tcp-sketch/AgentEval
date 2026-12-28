import pytest

from agenteval.core.exceptions import SpecificationError
from agenteval.core.spec.schemas import AgentSpecification, WorkflowSpecification
from agenteval.core.spec.versioning import SpecificationVersionStore


def _spec(description: str) -> WorkflowSpecification:
    return WorkflowSpecification(
        workflow_id="wf1",
        name="Support",
        description=description,
        agents=[
            AgentSpecification(
                agent_id="researcher",
                name="Researcher",
                role="Research Agent",
                description="Retrieves info.",
            )
        ],
        version="draft",
    )


def test_version_creation_retrieval_and_preservation() -> None:
    store = SpecificationVersionStore()

    v1 = store.create_version(_spec("Initial workflow"))
    v2 = store.create_version(_spec("Updated workflow"))

    assert v1.version == "v1"
    assert v2.version == "v2"
    assert store.list_versions() == ["v1", "v2"]
    assert store.get_version("v1").description == "Initial workflow"
    assert store.get_version("v2").description == "Updated workflow"
    assert store.get_latest().version == "v2"

    # Mutating returned snapshot does not alter stored history
    v1_copy = store.get_version("v1")
    v1_copy.description = "Mutated"
    assert store.get_version("v1").description == "Initial workflow"


def test_get_missing_version_raises() -> None:
    store = SpecificationVersionStore()
    with pytest.raises(SpecificationError, match="No specification versions"):
        store.get_latest()
    with pytest.raises(SpecificationError, match="not found"):
        store.get_version("v99")
