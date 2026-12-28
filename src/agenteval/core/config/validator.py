import re

from agenteval.core.config.schemas import AgentEvalConfig
from agenteval.core.exceptions import ConfigurationError

_ENTRYPOINT_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)


def validate_config(config: AgentEvalConfig) -> AgentEvalConfig:
    """Validate cross-field and configuration-level rules for AgentEvalConfig."""
    workflow = config.workflow

    if workflow.framework != "langgraph":
        raise ConfigurationError(
            f"Unsupported framework {workflow.framework!r}; only 'langgraph' is supported."
        )

    if not _ENTRYPOINT_PATTERN.match(workflow.entrypoint):
        raise ConfigurationError(
            f"Invalid workflow entrypoint {workflow.entrypoint!r}; "
            "expected 'module:attribute' format."
        )

    seen_agent_ids: set[str] = set()
    seen_nodes: dict[str, str] = {}

    for agent in workflow.agents:
        if agent.id in seen_agent_ids:
            raise ConfigurationError(f"Duplicate agent id: {agent.id!r}")
        seen_agent_ids.add(agent.id)

        if not agent.node_names:
            raise ConfigurationError(f"Agent {agent.id!r} must map to at least one node.")

        agent_nodes: set[str] = set()
        for node in agent.node_names:
            if not node.strip():
                raise ConfigurationError(f"Agent {agent.id!r} contains a blank node name.")
            if node in agent_nodes:
                raise ConfigurationError(
                    f"Agent {agent.id!r} contains duplicate node name: {node!r}"
                )
            agent_nodes.add(node)

            if node in seen_nodes:
                raise ConfigurationError(
                    f"Node {node!r} is assigned to multiple agents: "
                    f"{seen_nodes[node]!r} and {agent.id!r}."
                )
            seen_nodes[node] = agent.id

    return config
