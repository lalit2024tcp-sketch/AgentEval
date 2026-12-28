import pytest

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
from agenteval.core.exceptions import IntegrationError
from agenteval.integrations.langgraph.agent_mapper import map_agents_to_nodes


def _workflow_config() -> WorkflowConfig:
    return WorkflowConfig(
        id="customer_support",
        name="Customer Support",
        description="Handles customer queries.",
        framework="langgraph",
        entrypoint="my_app.workflow:build_workflow",
        agents=[
            AgentConfig(
                id="analyzer",
                name="Analyzer",
                role="Analyzer",
                description="Analyzes queries.",
                node_names=["analyze"],
            ),
            AgentConfig(
                id="responder",
                name="Responder",
                role="Generator",
                description="Generates responses.",
                node_names=["draft", "review"],
            ),
        ],
    )


def test_map_agents_to_nodes_success() -> None:
    mapping = map_agents_to_nodes(
        _workflow_config(),
        ["analyze", "draft", "review", "extra_unmapped"],
    )
    assert mapping == {
        "analyzer": ["analyze"],
        "responder": ["draft", "review"],
    }


def test_map_agents_to_nodes_reports_missing_nodes() -> None:
    with pytest.raises(IntegrationError, match="responder: review"):
        map_agents_to_nodes(_workflow_config(), ["analyze", "draft"])
