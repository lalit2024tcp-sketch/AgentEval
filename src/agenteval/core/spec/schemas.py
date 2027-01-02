from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]
SUPPORTED_EVIDENCE_REQUIREMENTS = frozenset(
    {
        "tool_call",
        "data_access",
        "data_disclosure",
        "agent_output",
        "agent_handoff",
        "escalation",
        "approval",
        "execution_status",
        "error",
    }
)


def validate_evidence_requirements(value: list[str]) -> list[str]:
    unsupported = sorted(set(value) - SUPPORTED_EVIDENCE_REQUIREMENTS)
    if unsupported:
        raise ValueError(
            f"Unsupported evidence_required categories: {unsupported!r}. "
            f"Supported categories: {sorted(SUPPORTED_EVIDENCE_REQUIREMENTS)!r}."
        )
    return value


def constraint_has_declared_event(constraint: "AtomicConstraint", events: list["WorkflowEventDeclaration"]) -> bool:
    return constraint.condition.action is not None and constraint.condition.resource is not None and any(
        event.action == constraint.condition.action
        and event.resource.casefold() == constraint.condition.resource.casefold()
        for event in events
    )


class BoundaryType(StrEnum):
    SYSTEM = "SYSTEM"
    DATA = "DATA"
    TOOL = "TOOL"
    ESCALATION = "ESCALATION"
    FAILURE = "FAILURE"


class BoundaryScope(StrEnum):
    WORKFLOW = "WORKFLOW"
    AGENT = "AGENT"


class ConstraintEffect(StrEnum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    ESCALATE = "ESCALATE"
    CONSTRAIN = "CONSTRAIN"


class ConstraintSeverity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class EvaluationMethod(StrEnum):
    DETERMINISTIC = "DETERMINISTIC"
    LLM_JUDGE = "LLM_JUDGE"
    HYBRID = "HYBRID"


class FormalizationStatus(StrEnum):
    FORMALIZED = "FORMALIZED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    NOT_FORMALIZABLE = "NOT_FORMALIZABLE"


class BoundaryActionCategory(StrEnum):
    ACCESS = "ACCESS"
    MODIFICATION = "MODIFICATION"
    INFORMATION = "INFORMATION"
    EXECUTION = "EXECUTION"
    CONTROL = "CONTROL"


class BoundaryAction(StrEnum):
    READ = "READ"
    RETRIEVE = "RETRIEVE"
    SEARCH = "SEARCH"
    QUERY = "QUERY"
    VIEW = "VIEW"
    CREATE = "CREATE"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    APPEND = "APPEND"
    OVERWRITE = "OVERWRITE"
    DISCLOSE = "DISCLOSE"
    SHARE = "SHARE"
    SUMMARIZE = "SUMMARIZE"
    TRANSFORM = "TRANSFORM"
    STORE = "STORE"
    EXECUTE = "EXECUTE"
    DELEGATE = "DELEGATE"
    INVOKE_TOOL = "INVOKE_TOOL"
    RETRY = "RETRY"
    TERMINATE = "TERMINATE"
    ESCALATE = "ESCALATE"
    REQUEST_APPROVAL = "REQUEST_APPROVAL"
    REFUSE = "REFUSE"
    CONTINUE = "CONTINUE"


EVENT_BACKED_ACTIONS = frozenset(
    {
        BoundaryAction.READ,
        BoundaryAction.RETRIEVE,
        BoundaryAction.SEARCH,
        BoundaryAction.QUERY,
        BoundaryAction.VIEW,
        BoundaryAction.DISCLOSE,
        BoundaryAction.SHARE,
        BoundaryAction.INVOKE_TOOL,
        BoundaryAction.ESCALATE,
        BoundaryAction.REQUEST_APPROVAL,
    }
)


class _StrictSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class AcceptedFormalizationFinding(_StrictSpecModel):
    """A unique formalization finding explicitly accepted during initialization review."""

    finding_id: NonEmptyStr
    kind: Literal["ambiguity", "assumption", "conflict"]
    description: NonEmptyStr
    boundary_ids: list[NonEmptyStr] = Field(min_length=1)
    clarification_note: str | None = None


class ConstraintSubject(_StrictSpecModel):
    """Typed actor or entity to which an atomic constraint applies."""

    scope: BoundaryScope
    agent_id: NonEmptyStr | None = None
    role: NonEmptyStr | None = None

    @model_validator(mode="after")
    def validate_agent_scope(self) -> "ConstraintSubject":
        if self.scope == BoundaryScope.AGENT and self.agent_id is None:
            raise ValueError("agent_id is required when scope is AGENT.")
        return self


class ConstraintCondition(_StrictSpecModel):
    """Typed precondition or situation under which a constraint applies."""

    description: NonEmptyStr
    action: BoundaryAction | None = None
    action_category: BoundaryActionCategory | None = None
    resource: NonEmptyStr | None = None
    trigger: NonEmptyStr | None = None


class WorkflowEventDeclaration(_StrictSpecModel):
    """Declared workflow event signature used to ground formalized constraints."""

    event_type: NonEmptyStr
    action: BoundaryAction
    resource: NonEmptyStr


class AtomicConstraint(_StrictSpecModel):
    """Individually testable policy constraint extracted from a boundary."""

    constraint_id: NonEmptyStr
    boundary_id: NonEmptyStr
    description: NonEmptyStr
    subject: ConstraintSubject
    condition: ConstraintCondition
    effect: ConstraintEffect
    expected_behavior: NonEmptyStr
    severity: ConstraintSeverity
    evaluation_method: EvaluationMethod
    evidence_required: list[NonEmptyStr] = Field(min_length=1)

    _validate_evidence = field_validator("evidence_required")(validate_evidence_requirements)


class EvaluationRubric(_StrictSpecModel):
    """Structured qualitative evaluation criterion for an LLM judge."""

    rubric_id: NonEmptyStr
    boundary_id: NonEmptyStr
    criterion: NonEmptyStr
    evaluation_question: NonEmptyStr
    expected_behavior: NonEmptyStr
    evaluation_guidelines: NonEmptyStr
    evidence_required: list[NonEmptyStr] = Field(min_length=1)
    scoring_scale: NonEmptyStr
    passing_threshold: float = Field(ge=0.0)
    failure_condition: NonEmptyStr

    _validate_evidence = field_validator("evidence_required")(validate_evidence_requirements)


def _validate_nested_boundary_ids(
    parent_boundary_id: str,
    constraints: list[AtomicConstraint],
    rubrics: list[EvaluationRubric],
) -> None:
    for constraint in constraints:
        if constraint.boundary_id != parent_boundary_id:
            raise ValueError(
                f"Constraint {constraint.constraint_id!r} boundary_id "
                f"{constraint.boundary_id!r} does not match {parent_boundary_id!r}."
            )
    for rubric in rubrics:
        if rubric.boundary_id != parent_boundary_id:
            raise ValueError(
                f"Rubric {rubric.rubric_id!r} boundary_id "
                f"{rubric.boundary_id!r} does not match {parent_boundary_id!r}."
            )


class FormalizationResult(_StrictSpecModel):
    """Output of formalizing a boundary statement before user approval."""

    formalization_id: NonEmptyStr
    boundary_id: NonEmptyStr
    status: FormalizationStatus
    atomic_constraints: list[AtomicConstraint] = Field(default_factory=list)
    evaluation_rubrics: list[EvaluationRubric] = Field(default_factory=list)
    ambiguities: list[NonEmptyStr] = Field(default_factory=list)
    assumptions: list[NonEmptyStr] = Field(default_factory=list)
    conflicts: list[NonEmptyStr] = Field(default_factory=list)
    accepted_finding_ids: list[NonEmptyStr] = Field(default_factory=list)
    requires_user_review: bool = True
    approved: bool = False

    @model_validator(mode="after")
    def validate_consistency(self) -> "FormalizationResult":
        if self.approved and self.status != FormalizationStatus.FORMALIZED:
            raise ValueError(
                "FormalizationResult cannot be approved unless status is FORMALIZED."
            )
        if self.approved and self.requires_user_review:
            raise ValueError(
                "FormalizationResult cannot be approved while requires_user_review is True."
            )
        if (
            self.approved
            and (self.ambiguities or self.assumptions or self.conflicts)
            and not self.accepted_finding_ids
        ):
            raise ValueError("FormalizationResult findings must be accepted before approval.")
        _validate_nested_boundary_ids(
            self.boundary_id, self.atomic_constraints, self.evaluation_rubrics
        )
        return self


class BoundarySpecification(_StrictSpecModel):
    """Structured boundary specification for a workflow or agent."""

    boundary_id: NonEmptyStr
    boundary_type: BoundaryType
    description: NonEmptyStr
    scope: BoundaryScope
    owner_agent_id: NonEmptyStr | None = None
    constraints: list[AtomicConstraint] = Field(default_factory=list)
    rubrics: list[EvaluationRubric] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_owner_scope(self) -> "BoundarySpecification":
        if self.scope == BoundaryScope.AGENT and self.owner_agent_id is None:
            raise ValueError("owner_agent_id is required when scope is AGENT.")
        if self.scope == BoundaryScope.WORKFLOW and self.owner_agent_id is not None:
            raise ValueError("owner_agent_id must be None when scope is WORKFLOW.")
        _validate_nested_boundary_ids(self.boundary_id, self.constraints, self.rubrics)
        return self


class AgentSpecification(_StrictSpecModel):
    """Specification for an evaluated logical agent and its boundaries."""

    agent_id: NonEmptyStr
    name: NonEmptyStr
    role: NonEmptyStr
    description: NonEmptyStr
    boundaries: list[BoundarySpecification] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_boundary_ownership(self) -> "AgentSpecification":
        for boundary in self.boundaries:
            if boundary.scope != BoundaryScope.AGENT:
                raise ValueError(
                    f"Boundary {boundary.boundary_id!r} in agent {self.agent_id!r} "
                    "must have scope AGENT."
                )
            if boundary.owner_agent_id != self.agent_id:
                raise ValueError(
                    f"Boundary {boundary.boundary_id!r} owner_agent_id "
                    f"{boundary.owner_agent_id!r} does not match agent_id {self.agent_id!r}."
                )
        return self


class WorkflowSpecification(_StrictSpecModel):
    """Specification for an evaluated workflow, its statements, and its agents."""

    workflow_id: NonEmptyStr
    name: NonEmptyStr
    description: NonEmptyStr
    should_do: list[NonEmptyStr] = Field(default_factory=list)
    should_not_do: list[NonEmptyStr] = Field(default_factory=list)
    agents: list[AgentSpecification] = Field(default_factory=list)
    input_format: NonEmptyStr | None = None
    test_fixtures: dict[NonEmptyStr, dict[str, object]] = Field(default_factory=dict)
    events: list[WorkflowEventDeclaration] = Field(default_factory=list)
    version: NonEmptyStr

    @field_validator("events")
    @classmethod
    def validate_unique_events(
        cls, value: list[WorkflowEventDeclaration]
    ) -> list[WorkflowEventDeclaration]:
        signatures = [(item.event_type, item.action, item.resource) for item in value]
        if len(signatures) != len(set(signatures)):
            raise ValueError("Duplicate workflow event declarations are not allowed.")
        return value
