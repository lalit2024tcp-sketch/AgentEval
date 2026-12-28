from collections.abc import Collection

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.exceptions import IntegrationError


def map_agents_to_nodes(
    workflow_config: WorkflowConfig,
    discovered_nodes: Collection[str],
) -> dict[str, list[str]]:
    """Map each configured agent ID to its validated graph nodes."""
    available_nodes = set(discovered_nodes)
    missing_by_agent: dict[str, list[str]] = {}
    mapping: dict[str, list[str]] = {}

    for agent in workflow_config.agents:
        missing = [node for node in agent.node_names if node not in available_nodes]
        if missing:
            missing_by_agent[agent.id] = missing
        else:
            mapping[agent.id] = list(agent.node_names)

    if missing_by_agent:
        details = "; ".join(
            f"{agent_id}: {', '.join(nodes)}"
            for agent_id, nodes in missing_by_agent.items()
        )
        raise IntegrationError(
            f"Configured agent nodes not found in workflow graph ({details})."
        )

    return mapping
