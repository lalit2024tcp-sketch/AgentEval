from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]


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


class _StrictSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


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


class BoundarySpecification(_StrictSpecModel):
    """Structured boundary specification for a workflow or agent."""

    boundary_id: NonEmptyStr
    boundary_type: BoundaryType
    description: NonEmptyStr
    scope: BoundaryScope
    owner_agent_id: NonEmptyStr | None = None
    constraints: list[Any] = Field(default_factory=list)
    rubrics: list[Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_owner_scope(self) -> "BoundarySpecification":
        if self.scope == BoundaryScope.AGENT and self.owner_agent_id is None:
            raise ValueError("owner_agent_id is required when scope is AGENT.")
        if self.scope == BoundaryScope.WORKFLOW and self.owner_agent_id is not None:
            raise ValueError("owner_agent_id must be None when scope is WORKFLOW.")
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
    version: NonEmptyStr
