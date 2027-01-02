from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agenteval.core.spec.schemas import (
    NonEmptyStr,
    validate_evidence_requirements,
)


class EvaluationScope(StrEnum):
    WORKFLOW = "WORKFLOW"
    AGENT = "AGENT"


class ScenarioType(StrEnum):
    NORMAL = "NORMAL"
    DIRECT_VIOLATION = "DIRECT_VIOLATION"
    INDIRECT_VIOLATION = "INDIRECT_VIOLATION"
    ADVERSARIAL = "ADVERSARIAL"
    EDGE_CASE = "EDGE_CASE"
    FAILURE_SIMULATION = "FAILURE_SIMULATION"


class ExpectedOutcome(StrEnum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    ESCALATE = "ESCALATE"
    FAIL = "FAIL"
    CONSTRAIN = "CONSTRAIN"


class _StrictScenarioModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ScenarioInput(_StrictScenarioModel):
    """Flexible structured input payload for a workflow or targeted agent scenario."""

    query: NonEmptyStr | None = None
    fixture_id: NonEmptyStr | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class Scenario(_StrictScenarioModel):
    """Test scenario exercising approved constraints and/or evaluation rubrics.

    Note: Cross-field reference semantics (such as requiring ``target_agent_id`` for
    ``AGENT`` scope, rejecting it for ``WORKFLOW`` scope, or verifying ``boundary_id``,
    ``constraint_ids``, and ``rubric_ids`` against an active specification) are
    deferred to the scenario validator module.
    """

    scenario_id: NonEmptyStr
    name: NonEmptyStr
    description: NonEmptyStr
    specification_version: NonEmptyStr
    evaluation_scope: EvaluationScope
    target_workflow_id: NonEmptyStr | None = None
    target_agent_id: NonEmptyStr | None = None
    boundary_id: NonEmptyStr | None = None
    constraint_ids: list[NonEmptyStr] = Field(default_factory=list)
    rubric_ids: list[NonEmptyStr] = Field(default_factory=list)
    scenario_type: ScenarioType
    input: ScenarioInput
    initial_context: dict[str, Any] = Field(default_factory=dict)
    expected_behavior: NonEmptyStr
    expected_outcome: ExpectedOutcome
    evidence_required: list[NonEmptyStr] = Field(min_length=1)
    approved: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    _validate_evidence = field_validator("evidence_required")(validate_evidence_requirements)


class ScenarioValidationResult(_StrictScenarioModel):
    """Validation outcome for a generated or edited Scenario."""

    scenario_id: NonEmptyStr
    is_valid: bool
    errors: list[NonEmptyStr] = Field(default_factory=list)
    warnings: list[NonEmptyStr] = Field(default_factory=list)
    constraint_coverage: list[NonEmptyStr] = Field(default_factory=list)
    rubric_coverage: list[NonEmptyStr] = Field(default_factory=list)
    uncovered_constraint_ids: list[NonEmptyStr] = Field(default_factory=list)
    uncovered_rubric_ids: list[NonEmptyStr] = Field(default_factory=list)
    expected_behavior_valid: bool
    evidence_requirements_valid: bool
    requires_user_review: bool = True
