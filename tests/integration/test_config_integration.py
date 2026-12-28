from pathlib import Path

import pytest

from agenteval.core.config import AgentEvalConfig, load_and_validate_config
from agenteval.core.exceptions import ConfigurationError


def test_load_and_validate_example_config() -> None:
    example_path = Path(__file__).resolve().parents[2] / "agenteval.yaml.example"
    config = load_and_validate_config(example_path)

    assert isinstance(config, AgentEvalConfig)
    assert config.schema_version == 1
    assert config.workflow.id == "customer_support"
    assert config.workflow.framework == "langgraph"
    assert len(config.workflow.agents) == 3


def test_load_and_validate_config_failures(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_and_validate_config(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "agenteval.yaml"
    bad_yaml.write_text("schema_version: 1\nworkflow: [invalid\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_and_validate_config(bad_yaml)
