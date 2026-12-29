from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agenteval.core.runner.schemas import _require_utc_datetime
from agenteval.core.spec.schemas import NonEmptyStr


class ObservabilityStatus(StrEnum):
    FULL = "FULL"
    PARTIAL = "PARTIAL"
    LIMITED = "LIMITED"


class _StrictObservabilityModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class RedactionConfig(_StrictObservabilityModel):
    """Policy controlling trace/evidence redaction and capture."""

    enabled: bool = True
    redact_secrets: bool = True
    redact_patterns: list[NonEmptyStr] = Field(default_factory=list)
    redact_fields: list[NonEmptyStr] = Field(default_factory=list)
    capture_full_io: bool = False
    store_retrieved_content: bool = False
    redaction_placeholder: NonEmptyStr = "[REDACTED]"


class ObservabilityReport(_StrictObservabilityModel):
    """Summary of what was observable and what limitations apply."""

    report_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    overall_status: ObservabilityStatus
    total_expected_operations: int | None = Field(default=None, ge=0)
    observed_operations: int = Field(default=0, ge=0)
    partially_observed_operations: int = Field(default=0, ge=0)
    unobserved_operations: int = Field(default=0, ge=0)
    instrumented_agents: list[NonEmptyStr] = Field(default_factory=list)
    uninstrumented_agents: list[NonEmptyStr] = Field(default_factory=list)
    unobserved_paths: list[NonEmptyStr] = Field(default_factory=list)
    limitations: list[NonEmptyStr] = Field(default_factory=list)
    coverage_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    generated_at: datetime

    @field_validator("generated_at")
    @classmethod
    def _validate_generated_at(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_counts(self) -> "ObservabilityReport":
        if self.total_expected_operations is not None:
            total = (
                self.observed_operations
                + self.partially_observed_operations
                + self.unobserved_operations
            )
            if total > self.total_expected_operations:
                raise ValueError("Operation counts cannot exceed total_expected_operations.")
        elif self.coverage_percentage is not None:
            raise ValueError("coverage_percentage requires total_expected_operations.")
        return self
