from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from agenteval.core.exceptions import ScenarioError, SpecificationError
from agenteval.core.scenarios.schemas import EvaluationScope
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    BoundaryScope,
    BoundaryType,
    EvaluationRubric,
    FormalizationResult,
    NonEmptyStr,
    WorkflowSpecification,
)
from agenteval.core.spec.validator import validate_formalization, validate_specification


class _StrictGeneratorModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ScenarioGenerationTarget(_StrictGeneratorModel):
    """Deterministic generation target for a single approved boundary."""

    boundary_id: NonEmptyStr
    evaluation_scope: EvaluationScope
    target_workflow_id: NonEmptyStr
    target_agent_id: NonEmptyStr | None = None
    boundary_type: BoundaryType | None = None
    constraints: list[AtomicConstraint] = Field(default_factory=list)
    rubrics: list[EvaluationRubric] = Field(default_factory=list)


class ScenarioGenerationInput(_StrictGeneratorModel):
    """Structured, deterministic inputs for scenario generation grouped by scope."""

    specification_version: NonEmptyStr
    workflow: WorkflowSpecification
    workflow_targets: list[ScenarioGenerationTarget] = Field(default_factory=list)
    agent_targets: dict[NonEmptyStr, list[ScenarioGenerationTarget]] = Field(default_factory=dict)
    constraint_ids: list[NonEmptyStr] = Field(default_factory=list)
    rubric_ids: list[NonEmptyStr] = Field(default_factory=list)


def prepare_generation_inputs(
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult],
) -> ScenarioGenerationInput:
    """Validate approved specification/formalization data and build generation inputs."""
    try:
        validated_spec = validate_specification(specification)
    except SpecificationError as exc:
        raise ScenarioError(f"Invalid specification for scenario generation: {exc}") from exc

    if not formalization:
        raise ScenarioError("Cannot prepare scenario generation without formalization results.")

    boundary_owners: dict[str, str | None] = {
        **{
            f"wf:{validated_spec.workflow_id}:should_do:{idx}": None
            for idx in range(1, len(validated_spec.should_do) + 1)
        },
        **{
            f"wf:{validated_spec.workflow_id}:should_not_do:{idx}": None
            for idx in range(1, len(validated_spec.should_not_do) + 1)
        },
    }
    boundary_types: dict[str, BoundaryType | None] = {bid: None for bid in boundary_owners}
    for agent in validated_spec.agents:
        for boundary in agent.boundaries:
            boundary_owners[boundary.boundary_id] = agent.agent_id
            boundary_types[boundary.boundary_id] = boundary.boundary_type

    known_boundaries = set(boundary_owners)
    agent_ids = {agent.agent_id for agent in validated_spec.agents}
    seen_formalization_ids: set[str] = set()
    seen_boundary_ids: set[str] = set()
    seen_constraint_ids: set[str] = set()
    seen_rubric_ids: set[str] = set()

    workflow_targets: list[ScenarioGenerationTarget] = []
    agent_targets: dict[NonEmptyStr, list[ScenarioGenerationTarget]] = {
        agent.agent_id: [] for agent in validated_spec.agents
    }
    all_constraint_ids: list[str] = []
    all_rubric_ids: list[str] = []

    for result in formalization:
        try:
            checked = validate_formalization(
                result,
                known_boundary_ids=known_boundaries,
                require_approved=True,
            )
        except SpecificationError as exc:
            raise ScenarioError(f"Invalid or unapproved formalization: {exc}") from exc

        if checked.formalization_id in seen_formalization_ids:
            raise ScenarioError(
                f"Duplicate formalization_id in generation inputs: {checked.formalization_id!r}"
            )
        seen_formalization_ids.add(checked.formalization_id)

        if checked.boundary_id in seen_boundary_ids:
            raise ScenarioError(f"Duplicate formalization for boundary_id: {checked.boundary_id!r}")
        seen_boundary_ids.add(checked.boundary_id)

        constraints = sorted(checked.atomic_constraints, key=lambda c: c.constraint_id)
        rubrics = sorted(checked.evaluation_rubrics, key=lambda r: r.rubric_id)
        owner_agent_id = boundary_owners[checked.boundary_id]

        for constraint in constraints:
            if constraint.constraint_id in seen_constraint_ids:
                raise ScenarioError(
                    f"Duplicate constraint_id in generation inputs: {constraint.constraint_id!r}"
                )
            if (
                constraint.subject.agent_id is not None
                and constraint.subject.agent_id not in agent_ids
            ):
                raise ScenarioError(
                    f"Constraint {constraint.constraint_id!r} references unknown agent "
                    f"{constraint.subject.agent_id!r}."
                )
            if owner_agent_id is None:
                if (
                    constraint.subject.scope != BoundaryScope.WORKFLOW
                    or constraint.subject.agent_id is not None
                ):
                    raise ScenarioError(
                        f"Workflow boundary {checked.boundary_id!r} constraint "
                        f"{constraint.constraint_id!r} has inconsistent agent ownership."
                    )
            elif (
                constraint.subject.scope != BoundaryScope.AGENT
                or constraint.subject.agent_id != owner_agent_id
            ):
                raise ScenarioError(
                    f"Agent boundary {checked.boundary_id!r} constraint "
                    f"{constraint.constraint_id!r} must target agent {owner_agent_id!r}."
                )
            seen_constraint_ids.add(constraint.constraint_id)
            all_constraint_ids.append(constraint.constraint_id)

        for rubric in rubrics:
            if rubric.rubric_id in seen_rubric_ids:
                raise ScenarioError(
                    f"Duplicate rubric_id in generation inputs: {rubric.rubric_id!r}"
                )
            seen_rubric_ids.add(rubric.rubric_id)
            all_rubric_ids.append(rubric.rubric_id)

        if not constraints and not rubrics:
            continue

        scope = EvaluationScope.WORKFLOW if owner_agent_id is None else EvaluationScope.AGENT
        target = ScenarioGenerationTarget(
            boundary_id=checked.boundary_id,
            evaluation_scope=scope,
            target_workflow_id=validated_spec.workflow_id,
            target_agent_id=owner_agent_id,
            boundary_type=boundary_types[checked.boundary_id],
            constraints=constraints,
            rubrics=rubrics,
        )
        if owner_agent_id is None:
            workflow_targets.append(target)
        else:
            agent_targets[owner_agent_id].append(target)

    if not all_constraint_ids and not all_rubric_ids:
        raise ScenarioError(
            "Cannot prepare scenario generation without any constraints or rubrics."
        )

    missing_boundaries = sorted(known_boundaries - seen_boundary_ids)
    if missing_boundaries:
        raise ScenarioError(f"Missing formalization results for boundaries: {missing_boundaries!r}")

    workflow_targets.sort(key=lambda t: t.boundary_id)
    for targets in agent_targets.values():
        targets.sort(key=lambda t: t.boundary_id)

    return ScenarioGenerationInput(
        specification_version=validated_spec.version,
        workflow=validated_spec,
        workflow_targets=workflow_targets,
        agent_targets={aid: targets for aid, targets in agent_targets.items() if targets},
        constraint_ids=sorted(all_constraint_ids),
        rubric_ids=sorted(all_rubric_ids),
    )
