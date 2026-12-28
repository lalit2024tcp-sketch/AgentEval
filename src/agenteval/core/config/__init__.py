from pathlib import Path

from agenteval.core.config.loader import load_config
from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.config.validator import validate_config


def load_and_validate_config(path: str | Path = "agenteval.yaml") -> AgentEvalConfig:
    """Load an agenteval.yaml file and run configuration validation."""
    config = load_config(path)
    return validate_config(config)


__all__ = [
    "AgentConfig",
    "AgentEvalConfig",
    "WorkflowConfig",
    "load_and_validate_config",
    "load_config",
    "validate_config",
]
