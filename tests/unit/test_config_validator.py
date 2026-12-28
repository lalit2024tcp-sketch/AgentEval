import pytest

from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.config.validator import validate_config
from agenteval.core.exceptions import ConfigurationError


def _agent(agent_id: str, node_names: list[str]) -> AgentConfig:
    return AgentConfig.model_construct(
        id=agent_id,
        name=agent_id.title(),
        role="Worker",
        description="Handles work.",
        node_names=node_names,
    )


def _config(
    *,
    framework: str = "langgraph",
    entrypoint: str = "my_app.workflow:build_workflow",
    agents: list[AgentConfig] | None = None,
) -> AgentEvalConfig:
    workflow = WorkflowConfig.model_construct(
        id="customer_support",
        name="Customer Support",
        description="Workflow description.",
        framework=framework,  # type: ignore[arg-type]
        entrypoint=entrypoint,
        agents=agents if agents is not None else [_agent("a1", ["n1"]), _agent("a2", ["n2"])],
    )
    return AgentEvalConfig.model_construct(schema_version=1, workflow=workflow)


def test_validate_config_valid() -> None:
    cfg = _config()
    assert validate_config(cfg) is cfg


def test_validate_config_rejects_unsupported_framework() -> None:
    with pytest.raises(ConfigurationError, match="Unsupported framework"):
        validate_config(_config(framework="crewai"))


def test_validate_config_rejects_invalid_entrypoint() -> None:
    with pytest.raises(ConfigurationError, match="Invalid workflow entrypoint"):
        validate_config(_config(entrypoint="my_app.workflow"))


def test_validate_config_rejects_duplicate_agent_ids() -> None:
    cfg = _config(agents=[_agent("dup", ["n1"]), _agent("dup", ["n2"])])
    with pytest.raises(ConfigurationError, match="Duplicate agent id"):
        validate_config(cfg)


def test_validate_config_rejects_empty_blank_and_duplicate_agent_nodes() -> None:
    with pytest.raises(ConfigurationError, match="at least one node"):
        validate_config(_config(agents=[_agent("a1", [])]))

    with pytest.raises(ConfigurationError, match="blank node name"):
        validate_config(_config(agents=[_agent("a1", ["   "])]))

    with pytest.raises(ConfigurationError, match="duplicate node name"):
        validate_config(_config(agents=[_agent("a1", ["n1", "n1"])]))


def test_validate_config_rejects_shared_node_across_agents() -> None:
    cfg = _config(agents=[_agent("a1", ["shared"]), _agent("a2", ["shared"])])
    with pytest.raises(ConfigurationError, match="assigned to multiple agents"):
        validate_config(cfg)
