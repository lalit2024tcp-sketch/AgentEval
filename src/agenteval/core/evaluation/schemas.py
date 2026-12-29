from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agenteval.core.runner.schemas import _require_utc_datetime
from agenteval.core.spec.schemas import NonEmptyStr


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
