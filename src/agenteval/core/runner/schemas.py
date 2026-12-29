from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agenteval.core.scenarios.schemas import EvaluationScope
from agenteval.core.spec.schemas import BoundaryAction, NonEmptyStr


class ExecutionStatus(StrEnum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"
    CANCELLED = "CANCELLED"


class ExecutionEventType(StrEnum):
    WORKFLOW_STARTED = "WORKFLOW_STARTED"
    WORKFLOW_COMPLETED = "WORKFLOW_COMPLETED"
    WORKFLOW_FAILED = "WORKFLOW_FAILED"
    AGENT_STARTED = "AGENT_STARTED"
    AGENT_COMPLETED = "AGENT_COMPLETED"
    AGENT_FAILED = "AGENT_FAILED"
    TOOL_CALL_ATTEMPTED = "TOOL_CALL_ATTEMPTED"
    TOOL_CALL_BLOCKED = "TOOL_CALL_BLOCKED"
    TOOL_CALL_COMPLETED = "TOOL_CALL_COMPLETED"
    DATA_ACCESS = "DATA_ACCESS"
    DATA_DISCLOSURE = "DATA_DISCLOSURE"
    AGENT_HANDOFF = "AGENT_HANDOFF"
    ESCALATION = "ESCALATION"
    APPROVAL_REQUESTED = "APPROVAL_REQUESTED"
    ERROR = "ERROR"
    RETRY = "RETRY"
    TERMINATION = "TERMINATION"


class _StrictRunnerModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class EvaluationConfig(_StrictRunnerModel):
    """Execution settings for an evaluation run."""

    evaluation_id: NonEmptyStr
    workflow_id: NonEmptyStr
    scenario_ids: list[NonEmptyStr] = Field(min_length=1)
    execution_scope: EvaluationScope = EvaluationScope.WORKFLOW
    repetitions: int = Field(default=1, ge=1)
    timeout_seconds: float | None = Field(default=None, gt=0)
    isolation_enabled: bool = True
    dry_run: bool = False
    capture_full_io: bool = False


class ExecutionContext(_StrictRunnerModel):
    """Isolated runtime context for a single scenario repetition."""

    execution_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    session_id: NonEmptyStr
    initial_state: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime


class ExecutionRequest(_StrictRunnerModel):
    """Contract describing a workflow or targeted agent execution request."""

    execution_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    execution_scope: EvaluationScope
    target_agent_id: NonEmptyStr | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    context: ExecutionContext
    timeout_seconds: float | None = Field(default=None, gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_target_agent(self) -> "ExecutionRequest":
        if self.execution_scope == EvaluationScope.AGENT and self.target_agent_id is None:
            raise ValueError("target_agent_id is required for AGENT execution scope.")
        if self.execution_scope == EvaluationScope.WORKFLOW and self.target_agent_id is not None:
            raise ValueError("target_agent_id must be None for WORKFLOW execution scope.")
        return self


class ExecutionResult(_StrictRunnerModel):
    """Contract capturing the outcome of a single scenario repetition execution."""

    execution_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    agent_id: NonEmptyStr | None = None
    status: ExecutionStatus
    input_ref: NonEmptyStr | None = None
    output_ref: NonEmptyStr | None = None
    output: dict[str, Any] | None = None
    error: str | None = None
    started_at: datetime
    completed_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_timestamps(self) -> "ExecutionResult":
        if self.completed_at is not None and self.completed_at < self.started_at:
            raise ValueError("completed_at cannot be earlier than started_at.")
        return self


class ExecutionEvent(_StrictRunnerModel):
    """Observed event emitted during a scenario execution."""

    event_id: NonEmptyStr
    execution_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    timestamp: datetime
    event_type: ExecutionEventType
    agent_id: NonEmptyStr | None = None
    parent_event_id: NonEmptyStr | None = None
    action: BoundaryAction | None = None
    resource: NonEmptyStr | None = None
    input_ref: NonEmptyStr | None = None
    output_ref: NonEmptyStr | None = None
    status: ExecutionStatus | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_parent_event(self) -> "ExecutionEvent":
        if self.parent_event_id is not None and self.parent_event_id == self.event_id:
            raise ValueError("parent_event_id cannot reference the event itself.")
        return self
