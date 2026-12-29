from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


def _require_utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware.")
    return value.astimezone(timezone.utc)


class EvaluationConfig(_StrictRunnerModel):
    """Execution settings for an evaluation run.

    ``execution_scope`` sets the run-level scope filter/default, while each
    ``Scenario.evaluation_scope`` defines the scope of that individual scenario.
    """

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
    """Isolated runtime context for a single scenario repetition.

    A logical scenario repetition is identified by
    ``(evaluation_id, scenario_id, repetition_number)``, whereas ``execution_id``
    identifies the concrete execution instance of that repetition.
    """

    execution_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    session_id: NonEmptyStr
    initial_state: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime

    @field_validator("started_at")
    @classmethod
    def _validate_started_at(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)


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
    def _validate_request(self) -> "ExecutionRequest":
        if self.execution_scope == EvaluationScope.AGENT and self.target_agent_id is None:
            raise ValueError("target_agent_id is required for AGENT execution scope.")
        if self.execution_scope == EvaluationScope.WORKFLOW and self.target_agent_id is not None:
            raise ValueError("target_agent_id must be None for WORKFLOW execution scope.")
        for field_name in ("execution_id", "evaluation_id", "scenario_id", "repetition_number"):
            if getattr(self, field_name) != getattr(self.context, field_name):
                raise ValueError(f"{field_name} must match context.{field_name}.")
        return self


class ExecutionResult(_StrictRunnerModel):
    """Contract capturing the outcome of a single execution instance."""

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
    events: list["ExecutionEvent"] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("started_at", "completed_at")
    @classmethod
    def _validate_timestamps_tz(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _require_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_status_and_timestamps(self) -> "ExecutionResult":
        if self.status == ExecutionStatus.RUNNING and self.completed_at is not None:
            raise ValueError("completed_at must be None when status is RUNNING.")
        if self.status != ExecutionStatus.RUNNING and self.completed_at is None:
            raise ValueError(f"completed_at is required when status is {self.status.value}.")
        if self.status == ExecutionStatus.FAILED and not self.error:
            raise ValueError("error description is required when status is FAILED.")
        if self.completed_at is not None and self.completed_at < self.started_at:
            raise ValueError("completed_at cannot be earlier than started_at.")
        return self


class ExecutionEvent(_StrictRunnerModel):
    """Observed event emitted during a scenario execution.

    Parent-event existence, cross-execution consistency, and cycle detection
    are deferred to collection-level validation.
    """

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

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp_tz(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_parent_event(self) -> "ExecutionEvent":
        if self.parent_event_id is not None and self.parent_event_id == self.event_id:
            raise ValueError("parent_event_id cannot reference the event itself.")
        return self


class ScenarioExecutionSummary(_StrictRunnerModel):
    """Aggregated execution counts and rates across repetitions for a scenario."""

    evaluation_id: NonEmptyStr
    scenario_id: NonEmptyStr
    total_executions: int = Field(ge=1)
    completed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    timed_out_count: int = Field(ge=0)
    cancelled_count: int = Field(ge=0)
    completion_rate: float = Field(ge=0.0, le=1.0)
    failure_rate: float = Field(ge=0.0, le=1.0)
    results: list[ExecutionResult] = Field(min_length=1)
