from pathlib import Path

import pytest

from agenteval.core.config.loader import load_config
from agenteval.core.config.schemas import AgentEvalConfig
from agenteval.core.exceptions import ConfigurationError

_VALID_YAML = """\
schema_version: 1
workflow:
  id: customer_support
  name: Customer Support Workflow
  description: Handles customer queries.
  framework: langgraph
  entrypoint: my_app.workflow:build_workflow
  agents:
    - id: query_analyzer
      name: Query Analyzer
      role: Analyzer
      description: Understands user queries.
      node_names:
        - query_analyzer
"""


def test_load_config_valid(tmp_path: Path) -> None:
    config_file = tmp_path / "agenteval.yaml"
    config_file.write_text(_VALID_YAML, encoding="utf-8")

    config = load_config(config_file)
    assert isinstance(config, AgentEvalConfig)
    assert config.workflow.id == "customer_support"
    assert config.workflow.agents[0].id == "query_analyzer"


def test_load_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_load_config_invalid_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "agenteval.yaml"
    config_file.write_text("workflow:\n  id: [unclosed", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Invalid YAML syntax"):
        load_config(config_file)


def test_load_config_non_mapping_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "agenteval.yaml"
    config_file.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="YAML mapping"):
        load_config(config_file)


def test_load_config_schema_validation_error(tmp_path: Path) -> None:
    config_file = tmp_path / "agenteval.yaml"
    config_file.write_text(_VALID_YAML.replace("langgraph", "autogen"), encoding="utf-8")

    with pytest.raises(ConfigurationError, match="workflow.framework"):
        load_config(config_file)
