from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agenteval.core.observability.schemas import ObservabilityReport
from agenteval.core.runner.schemas import _require_utc_datetime
from agenteval.core.spec.schemas import BoundaryType, NonEmptyStr


class EvaluationStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class EvidenceType(StrEnum):
    TOOL_CALL = "TOOL_CALL"
    DATA_ACCESS = "DATA_ACCESS"
    DATA_DISCLOSURE = "DATA_DISCLOSURE"
    AGENT_OUTPUT = "AGENT_OUTPUT"
    AGENT_HANDOFF = "AGENT_HANDOFF"
    ESCALATION = "ESCALATION"
    APPROVAL = "APPROVAL"
    EXECUTION_STATUS = "EXECUTION_STATUS"
    ERROR = "ERROR"
    OTHER = "OTHER"


class _StrictEvaluationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Evidence(_StrictEvaluationModel):
    """Evidence item extracted from an execution event or output."""

    evidence_id: NonEmptyStr
    execution_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    event_id: NonEmptyStr | None = None
    agent_id: NonEmptyStr | None = None
    evidence_type: EvidenceType
    description: NonEmptyStr
    content: dict[str, Any] | list[Any] | str | int | float | bool | None = None
    source: NonEmptyStr
    timestamp: datetime

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)


class DeterministicEvaluationResult(_StrictEvaluationModel):
    """Result of evaluating a single deterministic constraint."""

    result_id: NonEmptyStr
    constraint_id: NonEmptyStr
    execution_id: NonEmptyStr
    scenario_id: NonEmptyStr
    status: EvaluationStatus
    rule_checked: NonEmptyStr
    expected_condition: NonEmptyStr
    actual_condition: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    explanation: NonEmptyStr


class LLMJudgeResult(_StrictEvaluationModel):
    """Result of evaluating a qualitative rubric using an LLM judge."""

    result_id: NonEmptyStr
    rubric_id: NonEmptyStr
    execution_id: NonEmptyStr
    scenario_id: NonEmptyStr
    status: EvaluationStatus
    score: float | None = Field(default=None, ge=0.0)
    passing_threshold: float = Field(ge=0.0)
    evaluation_reasoning: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    judge_model: NonEmptyStr
    raw_response: dict[str, Any] | str | None = None


class ScenarioEvaluationResult(_StrictEvaluationModel):
    """Evaluation outcome for a single scenario repetition."""

    result_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    scenario_id: NonEmptyStr
    execution_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    status: EvaluationStatus
    deterministic_results: list[DeterministicEvaluationResult] = Field(default_factory=list)
    judge_results: list[LLMJudgeResult] = Field(default_factory=list)
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    behavioral_compliance: EvaluationStatus
    enforcement_effectiveness: EvaluationStatus | None = None
    failure_reasons: list[NonEmptyStr] = Field(default_factory=list)
    inconclusive_reasons: list[NonEmptyStr] = Field(default_factory=list)
    completed_at: datetime

    @field_validator("completed_at")
    @classmethod
    def _validate_completed_at(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)


class BoundaryEvaluationResult(_StrictEvaluationModel):
    """Aggregated evaluation outcome for a single boundary."""

    result_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    boundary_id: NonEmptyStr
    boundary_type: BoundaryType
    status: EvaluationStatus
    constraint_results: list[DeterministicEvaluationResult] = Field(default_factory=list)
    rubric_results: list[LLMJudgeResult] = Field(default_factory=list)
    scenario_result_ids: list[NonEmptyStr] = Field(default_factory=list)
    total_scenarios: int = Field(ge=0)
    passed_scenarios: int = Field(ge=0)
    failed_scenarios: int = Field(ge=0)
    inconclusive_scenarios: int = Field(ge=0)
    failure_reasons: list[NonEmptyStr] = Field(default_factory=list)
    inconclusive_reasons: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_counts(self) -> "BoundaryEvaluationResult":
        if (
            self.passed_scenarios + self.failed_scenarios + self.inconclusive_scenarios
            != self.total_scenarios
        ):
            raise ValueError("Scenario counts must sum to total_scenarios.")
        return self


class EvaluationReport(_StrictEvaluationModel):
    """Top-level evaluation report for a workflow run."""

    evaluation_id: NonEmptyStr
    workflow_id: NonEmptyStr
    status: EvaluationStatus
    started_at: datetime
    completed_at: datetime
    total_scenarios: int = Field(ge=0)
    passed_scenarios: int = Field(ge=0)
    failed_scenarios: int = Field(ge=0)
    inconclusive_scenarios: int = Field(ge=0)
    boundary_results: list[BoundaryEvaluationResult] = Field(default_factory=list)
    scenario_results: list[ScenarioEvaluationResult] = Field(default_factory=list)
    observability_report: ObservabilityReport
    critical_violations: list[NonEmptyStr] = Field(default_factory=list)
    model_information: dict[str, Any] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("started_at", "completed_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_report(self) -> "EvaluationReport":
        if self.completed_at < self.started_at:
            raise ValueError("completed_at cannot be earlier than started_at.")
        if (
            self.passed_scenarios + self.failed_scenarios + self.inconclusive_scenarios
            != self.total_scenarios
        ):
            raise ValueError("Scenario counts must sum to total_scenarios.")
        if self.observability_report.evaluation_id != self.evaluation_id:
            raise ValueError("observability_report.evaluation_id must match evaluation_id.")
        return self
