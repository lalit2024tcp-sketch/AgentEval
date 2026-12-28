from collections.abc import Collection

from pydantic import ValidationError

from agenteval.core.exceptions import SpecificationError
from agenteval.core.spec.schemas import (
    BoundaryScope,
    FormalizationResult,
    FormalizationStatus,
    WorkflowSpecification,
)


def _format_validation_error(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc']) or 'root'}: {err['msg']}"
        for err in exc.errors()
    )


def validate_specification(spec: WorkflowSpecification) -> WorkflowSpecification:
    """Validate a WorkflowSpecification's fields, references, and ownership."""
    try:
        validated = WorkflowSpecification.model_validate(spec.model_dump())
    except ValidationError as exc:
        raise SpecificationError(
            f"Invalid workflow specification: {_format_validation_error(exc)}"
        ) from exc

    if not validated.agents:
        raise SpecificationError("Workflow specification must contain at least one agent.")

    agent_ids = {agent.agent_id for agent in validated.agents}
    if len(agent_ids) != len(validated.agents):
        raise SpecificationError("Duplicate agent_id found in workflow specification.")

    seen_boundaries: set[str] = set()
    seen_constraints: set[str] = set()
    seen_rubrics: set[str] = set()

    for agent in validated.agents:
        for boundary in agent.boundaries:
            if boundary.boundary_id in seen_boundaries:
                raise SpecificationError(
                    f"Duplicate boundary_id: {boundary.boundary_id!r}"
                )
            seen_boundaries.add(boundary.boundary_id)

            if boundary.scope != BoundaryScope.AGENT or boundary.owner_agent_id != agent.agent_id:
                raise SpecificationError(
                    f"Boundary {boundary.boundary_id!r} ownership does not match "
                    f"agent {agent.agent_id!r}."
                )

            for constraint in boundary.constraints:
                if constraint.constraint_id in seen_constraints:
                    raise SpecificationError(
                        f"Duplicate constraint_id: {constraint.constraint_id!r}"
                    )
                seen_constraints.add(constraint.constraint_id)
                if constraint.boundary_id != boundary.boundary_id:
                    raise SpecificationError(
                        f"Constraint {constraint.constraint_id!r} references unknown "
                        f"boundary {constraint.boundary_id!r}."
                    )
                if (
                    constraint.subject.scope == BoundaryScope.AGENT
                    and constraint.subject.agent_id not in agent_ids
                ):
                    raise SpecificationError(
                        f"Constraint {constraint.constraint_id!r} references unknown "
                        f"agent {constraint.subject.agent_id!r}."
                    )

            for rubric in boundary.rubrics:
                if rubric.rubric_id in seen_rubrics:
                    raise SpecificationError(f"Duplicate rubric_id: {rubric.rubric_id!r}")
                seen_rubrics.add(rubric.rubric_id)
                if rubric.boundary_id != boundary.boundary_id:
                    raise SpecificationError(
                        f"Rubric {rubric.rubric_id!r} references unknown "
                        f"boundary {rubric.boundary_id!r}."
                    )

    return validated


def validate_formalization(
    result: FormalizationResult,
    *,
    known_boundary_ids: Collection[str] | None = None,
    require_approved: bool = True,
) -> FormalizationResult:
    """Validate formalization consistency, boundary references, and approval state."""
    try:
        validated = FormalizationResult.model_validate(result.model_dump())
    except ValidationError as exc:
        raise SpecificationError(
            f"Invalid formalization result: {_format_validation_error(exc)}"
        ) from exc

    if require_approved and known_boundary_ids is None:
        raise SpecificationError(
            "known_boundary_ids is required when require_approved is True."
        )

    if known_boundary_ids is not None and validated.boundary_id not in known_boundary_ids:
        raise SpecificationError(
            f"Formalization {validated.formalization_id!r} references unknown "
            f"boundary {validated.boundary_id!r}."
        )

    if require_approved:
        if validated.ambiguities:
            raise SpecificationError(
                f"Formalization {validated.formalization_id!r} has unresolved ambiguities."
            )
        if validated.conflicts:
            raise SpecificationError(
                f"Formalization {validated.formalization_id!r} has unresolved conflicts."
            )
        if validated.status != FormalizationStatus.FORMALIZED or not validated.approved:
            raise SpecificationError(
                f"Formalization {validated.formalization_id!r} is not approved."
            )

    return validated
