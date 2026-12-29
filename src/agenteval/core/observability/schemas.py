from datetime import datetime
from enum import StrEnum
import re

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

    @field_validator("redact_patterns", "redact_fields")
    @classmethod
    def _validate_unique_entries(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Duplicate entries are not allowed.")
        return value

    @field_validator("redact_patterns")
    @classmethod
    def _validate_regex_patterns(cls, value: list[str]) -> list[str]:
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern '{pattern}': {exc}") from exc
        return value


class ObservabilityReport(_StrictObservabilityModel):
    """Summary of what was observable and what limitations apply.

    Contract notes:
    - ``FULL`` requires known ``total_expected_operations`` and zero unobserved or
      partially observed operations, ``uninstrumented_agents``, or ``unobserved_paths``.
    - ``PARTIAL`` vs ``LIMITED`` thresholds are not defined by the PRD; the schema
      only rejects ``LIMITED`` when 100% of expected operations are observed with no gaps.
    - ``coverage_percentage`` is calculated externally; the schema validates only its
      ``[0.0, 100.0]`` range and that ``total_expected_operations > 0`` when set.
    """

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

    @field_validator("instrumented_agents", "uninstrumented_agents", "unobserved_paths", "limitations")
    @classmethod
    def _validate_unique_lists(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Duplicate entries are not allowed.")
        return value

    @model_validator(mode="after")
    def _validate_counts_and_status(self) -> "ObservabilityReport":
        if set(self.instrumented_agents) & set(self.uninstrumented_agents):
            raise ValueError("Agents cannot appear in both instrumented_agents and uninstrumented_agents.")
        if self.total_expected_operations is not None:
            total = (
                self.observed_operations
                + self.partially_observed_operations
                + self.unobserved_operations
            )
            if total != self.total_expected_operations:
                raise ValueError(
                    "observed_operations + partially_observed_operations + "
                    "unobserved_operations must equal total_expected_operations."
                )
            if self.total_expected_operations == 0 and self.coverage_percentage is not None:
                raise ValueError("coverage_percentage cannot be set when total_expected_operations is 0.")
        elif self.coverage_percentage is not None:
            raise ValueError("coverage_percentage requires total_expected_operations.")

        if self.overall_status == ObservabilityStatus.FULL and (
            self.total_expected_operations is None
            or self.unobserved_operations > 0
            or self.partially_observed_operations > 0
            or self.uninstrumented_agents
            or self.unobserved_paths
        ):
            raise ValueError(
                "FULL observability requires known total_expected_operations and no unobserved items."
            )
        if (
            self.overall_status == ObservabilityStatus.LIMITED
            and self.total_expected_operations is not None
            and self.total_expected_operations > 0
            and self.observed_operations == self.total_expected_operations
            and not self.uninstrumented_agents
            and not self.unobserved_paths
        ):
            raise ValueError("LIMITED observability is inconsistent with 100% observed operations.")
        return self
