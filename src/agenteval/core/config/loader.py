from pathlib import Path

import yaml
from pydantic import ValidationError

from agenteval.core.config.schemas import AgentEvalConfig
from agenteval.core.exceptions import ConfigurationError


def load_config(path: str | Path = "agenteval.yaml") -> AgentEvalConfig:
    """Load and validate an agenteval.yaml configuration file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file not found: {config_path}")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(f"Failed to read configuration file {config_path}: {exc}") from exc

    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML syntax in {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigurationError(f"Configuration in {config_path} must be a YAML mapping.")

    try:
        return AgentEvalConfig.model_validate(data)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in err['loc']) or 'root'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConfigurationError(f"Invalid configuration in {config_path}: {details}") from exc
