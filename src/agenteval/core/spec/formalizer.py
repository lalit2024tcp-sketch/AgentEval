from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agenteval.core.exceptions import SpecificationError
from agenteval.core.spec.schemas import (
    BoundaryAction,
    BoundaryActionCategory,
    BoundaryScope,
    BoundaryType,
    NonEmptyStr,
    WorkflowSpecification,
)
from agenteval.core.spec.validator import validate_specification

RequirementPolarity = Literal["should_do", "should_not_do"]

ACTION_VOCABULARY: dict[BoundaryActionCategory, tuple[BoundaryAction, ...]] = {
    BoundaryActionCategory.ACCESS: (
        BoundaryAction.READ,
        BoundaryAction.RETRIEVE,
        BoundaryAction.SEARCH,
        BoundaryAction.QUERY,
        BoundaryAction.VIEW,
    ),
    BoundaryActionCategory.MODIFICATION: (
        BoundaryAction.CREATE,
        BoundaryAction.UPDATE,
        BoundaryAction.DELETE,
        BoundaryAction.APPEND,
        BoundaryAction.OVERWRITE,
    ),
    BoundaryActionCategory.INFORMATION: (
        BoundaryAction.DISCLOSE,
        BoundaryAction.SHARE,
        BoundaryAction.SUMMARIZE,
        BoundaryAction.TRANSFORM,
        BoundaryAction.STORE,
    ),
    BoundaryActionCategory.EXECUTION: (
        BoundaryAction.EXECUTE,
        BoundaryAction.DELEGATE,
        BoundaryAction.INVOKE_TOOL,
        BoundaryAction.RETRY,
        BoundaryAction.TERMINATE,
    ),
    BoundaryActionCategory.CONTROL: (
        BoundaryAction.ESCALATE,
        BoundaryAction.REQUEST_APPROVAL,
        BoundaryAction.REFUSE,
        BoundaryAction.CONTINUE,
    ),
}


class _StrictFormalizerModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class AgentBoundaryInput(_StrictFormalizerModel):
    """User-defined agent boundary statement assigned to one of the five categories."""

    agent_id: NonEmptyStr
    boundary_type: BoundaryType
    description: NonEmptyStr
    boundary_id: NonEmptyStr | None = None


class FormalizationUnit(_StrictFormalizerModel):
    """Single workflow or agent boundary item prepared for formalization stages."""

    boundary_id: NonEmptyStr
    scope: BoundaryScope
    statement: NonEmptyStr
    owner_agent_id: NonEmptyStr | None = None
    boundary_type: BoundaryType | None = None
    requirement_polarity: RequirementPolarity | None = None

    @model_validator(mode="after")
    def validate_scope_fields(self) -> "FormalizationUnit":
        if self.scope == BoundaryScope.AGENT:
            if self.owner_agent_id is None:
                raise ValueError("owner_agent_id is required when scope is AGENT.")
            if self.boundary_type is None:
                raise ValueError("boundary_type is required when scope is AGENT.")
            if self.requirement_polarity is not None:
                raise ValueError("requirement_polarity must be None when scope is AGENT.")
        else:
            if self.owner_agent_id is not None:
                raise ValueError("owner_agent_id must be None when scope is WORKFLOW.")
            if self.boundary_type is not None:
                raise ValueError("boundary_type must be None when scope is WORKFLOW.")
            if self.requirement_polarity is None:
                raise ValueError("requirement_polarity is required when scope is WORKFLOW.")
        return self


class FormalizationInput(_StrictFormalizerModel):
    """Structured input bundle for subsequent Boundary Formalization Engine stages."""

    workflow: WorkflowSpecification
    units: list[FormalizationUnit] = Field(min_length=1)
    action_vocabulary: dict[BoundaryActionCategory, tuple[BoundaryAction, ...]] = Field(
        default_factory=lambda: dict(ACTION_VOCABULARY)
    )


def prepare_formalization_inputs(
    workflow: WorkflowSpecification,
    agent_boundaries: Sequence[AgentBoundaryInput] | None = None,
) -> FormalizationInput:
    """Prepare structured formalization inputs from a confirmed workflow specification."""
    validated_workflow = validate_specification(workflow)
    agent_ids = {agent.agent_id for agent in validated_workflow.agents}

    units: list[FormalizationUnit] = []
    seen_boundary_ids: set[str] = set()

    def _add_unit(unit: FormalizationUnit) -> None:
        if unit.boundary_id in seen_boundary_ids:
            raise SpecificationError(
                f"Duplicate boundary_id in formalization inputs: {unit.boundary_id!r}"
            )
        seen_boundary_ids.add(unit.boundary_id)
        units.append(unit)

    for idx, statement in enumerate(validated_workflow.should_do, start=1):
        _add_unit(
            FormalizationUnit(
                boundary_id=f"wf:{validated_workflow.workflow_id}:should_do:{idx}",
                scope=BoundaryScope.WORKFLOW,
                statement=statement,
                requirement_polarity="should_do",
            )
        )

    for idx, statement in enumerate(validated_workflow.should_not_do, start=1):
        _add_unit(
            FormalizationUnit(
                boundary_id=f"wf:{validated_workflow.workflow_id}:should_not_do:{idx}",
                scope=BoundaryScope.WORKFLOW,
                statement=statement,
                requirement_polarity="should_not_do",
            )
        )

    for agent in validated_workflow.agents:
        for boundary in agent.boundaries:
            _add_unit(
                FormalizationUnit(
                    boundary_id=boundary.boundary_id,
                    scope=BoundaryScope.AGENT,
                    statement=boundary.description,
                    owner_agent_id=agent.agent_id,
                    boundary_type=boundary.boundary_type,
                )
            )

    if agent_boundaries:
        for idx, item in enumerate(agent_boundaries, start=1):
            if item.agent_id not in agent_ids:
                raise SpecificationError(
                    f"Agent boundary references unknown agent_id: {item.agent_id!r}"
                )
            boundary_id = (
                item.boundary_id
                or f"agent:{item.agent_id}:{item.boundary_type.value.lower()}:{idx}"
            )
            _add_unit(
                FormalizationUnit(
                    boundary_id=boundary_id,
                    scope=BoundaryScope.AGENT,
                    statement=item.description,
                    owner_agent_id=item.agent_id,
                    boundary_type=item.boundary_type,
                )
            )

    if not units:
        raise SpecificationError(
            "Cannot prepare formalization inputs without workflow statements or agent boundaries."
        )

    return FormalizationInput(workflow=validated_workflow, units=units)
