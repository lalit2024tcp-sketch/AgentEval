import re
from typing import Any, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agenteval.core.runner.schemas import ExecutionEventType
from agenteval.core.spec.schemas import BoundaryAction

NonEmptyStr = Annotated[str, Field(min_length=1)]

_ENTRYPOINT_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)


class _StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class AgentConfig(_StrictConfigModel):
    """Configuration for a logical agent mapped to LangGraph nodes."""

    id: NonEmptyStr
    name: NonEmptyStr
    role: NonEmptyStr
    description: NonEmptyStr
    node_names: list[NonEmptyStr] = Field(min_length=1)

    @field_validator("node_names")
    @classmethod
    def validate_unique_node_names(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("Duplicate node names within an agent are not allowed.")
        return value


class WorkflowEventConfig(_StrictConfigModel):
    """An event signature emitted by the workflow and available to evaluation."""

    event_type: ExecutionEventType
    action: BoundaryAction
    resource: NonEmptyStr


class WorkflowConfig(_StrictConfigModel):
    """Configuration for the target LangGraph workflow."""

    id: NonEmptyStr
    name: NonEmptyStr
    description: NonEmptyStr
    framework: Literal["langgraph"]
    entrypoint: NonEmptyStr
    agents: list[AgentConfig] = Field(min_length=1)
    input_format: NonEmptyStr | None = None
    test_fixtures: dict[NonEmptyStr, dict[str, Any]] = Field(default_factory=dict)
    events: list[WorkflowEventConfig] = Field(default_factory=list)

    @field_validator("events")
    @classmethod
    def validate_unique_events(cls, value: list[WorkflowEventConfig]) -> list[WorkflowEventConfig]:
        signatures = [(item.event_type, item.action, item.resource) for item in value]
        if len(signatures) != len(set(signatures)):
            raise ValueError("Duplicate workflow event declarations are not allowed.")
        return value

    @field_validator("entrypoint")
    @classmethod
    def validate_entrypoint_format(cls, value: str) -> str:
        if not _ENTRYPOINT_PATTERN.match(value):
            raise ValueError("Entrypoint must be in 'module:attribute' format.")
        return value

    @field_validator("agents")
    @classmethod
    def validate_agent_uniqueness(cls, value: list[AgentConfig]) -> list[AgentConfig]:
        seen_ids: set[str] = set()
        seen_nodes: set[str] = set()
        for agent in value:
            if agent.id in seen_ids:
                raise ValueError(f"Duplicate agent id: {agent.id!r}")
            seen_ids.add(agent.id)
            for node in agent.node_names:
                if node in seen_nodes:
                    raise ValueError(
                        f"Node {node!r} cannot be assigned to multiple agents."
                    )
                seen_nodes.add(node)
        return value


class AgentEvalConfig(_StrictConfigModel):
    """Root configuration schema for agenteval.yaml."""

    schema_version: Literal[1]
    workflow: WorkflowConfig
