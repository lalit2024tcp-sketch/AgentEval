from dataclasses import dataclass

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.exceptions import IntegrationError
from agenteval.integrations.langgraph.agent_mapper import map_agents_to_nodes
from agenteval.integrations.langgraph.node_discovery import discover_nodes
from agenteval.integrations.langgraph.workflow_loader import load_workflow


@dataclass(frozen=True)
class WorkflowDiscoveryResult:
    """Validated LangGraph workflow node discovery and agent mapping result."""

    workflow_id: str
    discovered_nodes: list[str]
    agent_node_mappings: dict[str, list[str]]


def discover_workflow(config: WorkflowConfig) -> WorkflowDiscoveryResult:
    """Load a LangGraph workflow, discover its nodes, and validate agent mappings."""
    if not config.agents:
        raise IntegrationError("Workflow configuration must define at least one agent.")

    workflow = load_workflow(config)
    discovered_nodes = discover_nodes(workflow)
    agent_node_mappings = map_agents_to_nodes(config, discovered_nodes)

    return WorkflowDiscoveryResult(
        workflow_id=config.id,
        discovered_nodes=discovered_nodes,
        agent_node_mappings=agent_node_mappings,
    )


__all__ = [
    "WorkflowDiscoveryResult",
    "discover_nodes",
    "discover_workflow",
    "load_workflow",
    "map_agents_to_nodes",
]
