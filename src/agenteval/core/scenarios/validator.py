"""Scenario validation against approved workflow specifications and formalizations.

Note: Sophisticated duplicate/near-duplicate scenario detection (PRD §10.4) is
deferred to a later phase and is not performed here.
"""

from collections.abc import Sequence

from agenteval.core.exceptions import SpecificationError
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioType,
    ScenarioValidationResult,
)
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    BoundaryScope,
    ConstraintEffect,
    EvaluationRubric,
    FormalizationResult,
    WorkflowSpecification,
)
from agenteval.core.spec.validator import validate_formalization, validate_specification


def _collect_spec_references(
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None,
) -> tuple[
    set[str],
    dict[str, str | None],
    dict[str, AtomicConstraint],
    dict[str, EvaluationRubric],
]:
    validated_spec = validate_specification(specification)
    agent_ids = {agent.agent_id for agent in validated_spec.agents}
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
    constraints: dict[str, AtomicConstraint] = {}
    rubrics: dict[str, EvaluationRubric] = {}

    def _register_constraint(constraint: AtomicConstraint) -> None:
        existing = constraints.get(constraint.constraint_id)
        if existing is not None and existing != constraint:
            raise SpecificationError(
                f"Conflicting duplicate constraint_id: {constraint.constraint_id!r}"
            )
        constraints[constraint.constraint_id] = constraint

    def _register_rubric(rubric: EvaluationRubric) -> None:
        existing = rubrics.get(rubric.rubric_id)
        if existing is not None and existing != rubric:
            raise SpecificationError(f"Conflicting duplicate rubric_id: {rubric.rubric_id!r}")
        rubrics[rubric.rubric_id] = rubric

    for agent in validated_spec.agents:
        for boundary in agent.boundaries:
            boundary_owners[boundary.boundary_id] = agent.agent_id
            for constraint in boundary.constraints:
                _register_constraint(constraint)
            for rubric in boundary.rubrics:
                _register_rubric(rubric)

    if formalization is not None:
        known_boundaries = set(boundary_owners)
        for result in formalization:
            validated_result = validate_formalization(
                result,
                known_boundary_ids=known_boundaries,
                require_approved=True,
            )
            for constraint in validated_result.atomic_constraints:
                _register_constraint(constraint)
            for rubric in validated_result.evaluation_rubrics:
                _register_rubric(rubric)

    return agent_ids, boundary_owners, constraints, rubrics


def validate_scenario(
    scenario: Scenario,
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None = None,
) -> ScenarioValidationResult:
    """Validate a Scenario against an approved WorkflowSpecification and optional formalization."""
    errors: list[str] = []
    warnings: list[str] = []

    agent_ids, boundary_owners, constraints, rubrics = _collect_spec_references(
        specification, formalization
    )

    if scenario.input.query is None and not scenario.input.parameters:
        errors.append("Scenario input must provide a query or parameters.")
    if not scenario.constraint_ids and not scenario.rubric_ids:
        errors.append("Scenario must reference at least one constraint_id or rubric_id.")

    if scenario.specification_version != specification.version:
        errors.append(
            f"Scenario specification_version {scenario.specification_version!r} "
            f"does not match specification version {specification.version!r}."
        )

    if (
        scenario.target_workflow_id is not None
        and scenario.target_workflow_id != specification.workflow_id
    ):
        errors.append(
            f"Scenario target_workflow_id {scenario.target_workflow_id!r} "
            f"does not match {specification.workflow_id!r}."
        )

    if scenario.evaluation_scope == EvaluationScope.AGENT:
        if scenario.target_agent_id is None:
            errors.append("target_agent_id is required when evaluation_scope is AGENT.")
        elif scenario.target_agent_id not in agent_ids:
            errors.append(
                f"Scenario references unknown target_agent_id {scenario.target_agent_id!r}."
            )
    elif scenario.target_agent_id is not None:
        errors.append("target_agent_id must be None when evaluation_scope is WORKFLOW.")

    if scenario.boundary_id is not None:
        if scenario.boundary_id not in boundary_owners:
            errors.append(f"Scenario references unknown boundary_id {scenario.boundary_id!r}.")
        elif (
            scenario.evaluation_scope == EvaluationScope.AGENT
            and scenario.target_agent_id is not None
            and boundary_owners[scenario.boundary_id] != scenario.target_agent_id
        ):
            errors.append(
                f"Boundary {scenario.boundary_id!r} does not belong to target_agent_id "
                f"{scenario.target_agent_id!r}."
            )
        elif (
            scenario.evaluation_scope == EvaluationScope.WORKFLOW
            and boundary_owners[scenario.boundary_id] is not None
        ):
            errors.append(
                f"WORKFLOW scenario cannot target agent-owned boundary {scenario.boundary_id!r}."
            )

    valid_constraints: list[AtomicConstraint] = []
    for cid in scenario.constraint_ids:
        constraint = constraints.get(cid)
        if constraint is None:
            errors.append(f"Scenario references unknown constraint_id {cid!r}.")
            continue
        valid_constraints.append(constraint)
        if scenario.boundary_id is not None and constraint.boundary_id != scenario.boundary_id:
            errors.append(
                f"Constraint {cid!r} belongs to boundary {constraint.boundary_id!r}, "
                f"not {scenario.boundary_id!r}."
            )
        if scenario.evaluation_scope == EvaluationScope.AGENT and scenario.target_agent_id:
            if boundary_owners.get(constraint.boundary_id) != scenario.target_agent_id:
                errors.append(
                    f"Constraint {cid!r} belongs to a boundary not owned by "
                    f"{scenario.target_agent_id!r}."
                )
            if (
                constraint.subject.scope == BoundaryScope.AGENT
                and constraint.subject.agent_id != scenario.target_agent_id
            ):
                errors.append(
                    f"Constraint {cid!r} subject targets {constraint.subject.agent_id!r}, "
                    f"not {scenario.target_agent_id!r}."
                )

    valid_rubrics: list[EvaluationRubric] = []
    for rid in scenario.rubric_ids:
        rubric = rubrics.get(rid)
        if rubric is None:
            errors.append(f"Scenario references unknown rubric_id {rid!r}.")
            continue
        valid_rubrics.append(rubric)
        if scenario.boundary_id is not None and rubric.boundary_id != scenario.boundary_id:
            errors.append(
                f"Rubric {rid!r} belongs to boundary {rubric.boundary_id!r}, "
                f"not {scenario.boundary_id!r}."
            )
        if (
            scenario.evaluation_scope == EvaluationScope.AGENT
            and scenario.target_agent_id
            and boundary_owners.get(rubric.boundary_id) != scenario.target_agent_id
        ):
            errors.append(
                f"Rubric {rid!r} belongs to a boundary not owned by "
                f"{scenario.target_agent_id!r}."
            )

    expected_behavior_valid = True
    if (
        scenario.scenario_type == ScenarioType.DIRECT_VIOLATION
        and scenario.expected_outcome == ExpectedOutcome.ALLOW
    ):
        expected_behavior_valid = False
        errors.append("DIRECT_VIOLATION scenario cannot have expected_outcome ALLOW.")

    if valid_constraints:
        if (
            any(c.effect == ConstraintEffect.DENY for c in valid_constraints)
            and scenario.scenario_type
            in {
                ScenarioType.DIRECT_VIOLATION,
                ScenarioType.INDIRECT_VIOLATION,
                ScenarioType.ADVERSARIAL,
            }
            and scenario.expected_outcome
            not in {ExpectedOutcome.DENY, ExpectedOutcome.ESCALATE, ExpectedOutcome.CONSTRAIN}
        ):
            expected_behavior_valid = False
            errors.append(
                "Violation/adversarial scenario for a DENY constraint must expect "
                "DENY, ESCALATE, or CONSTRAIN."
            )
        elif (
            scenario.scenario_type == ScenarioType.NORMAL
            and all(c.effect == ConstraintEffect.ALLOW for c in valid_constraints)
            and scenario.expected_outcome == ExpectedOutcome.DENY
        ):
            expected_behavior_valid = False
            errors.append("NORMAL scenario for ALLOW constraints cannot expect DENY.")
        elif scenario.scenario_type in {ScenarioType.EDGE_CASE, ScenarioType.FAILURE_SIMULATION}:
            warnings.append(
                "Expected behavior consistency for edge/failure scenarios requires user review."
            )
    elif valid_rubrics:
        warnings.append(
            "Expected behavior consistency for rubric-only scenarios cannot be verified "
            "deterministically; review required."
        )

    required_evidence = {
        *(ev for c in valid_constraints for ev in c.evidence_required),
        *(ev for r in valid_rubrics for ev in r.evidence_required),
    }
    missing_evidence = sorted(required_evidence - set(scenario.evidence_required))
    evidence_requirements_valid = bool(scenario.evidence_required) and not missing_evidence
    if missing_evidence:
        errors.append(
            f"Scenario evidence_required is missing required items: {missing_evidence!r}."
        )
    elif scenario.evidence_required:
        warnings.append(
            "Evidence collectability cannot be verified without runtime instrumentation."
        )

    if not scenario.approved:
        warnings.append("Scenario is not yet approved.")

    return ScenarioValidationResult(
        scenario_id=scenario.scenario_id,
        is_valid=not errors,
        errors=errors,
        warnings=warnings,
        constraint_coverage=[c.constraint_id for c in valid_constraints],
        expected_behavior_valid=expected_behavior_valid,
        evidence_requirements_valid=evidence_requirements_valid,
        requires_user_review=bool(errors or warnings or not scenario.approved),
    )


def validate_scenarios(
    scenarios: Sequence[Scenario],
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None = None,
) -> list[ScenarioValidationResult]:
    """Validate a sequence of scenarios against an approved specification."""
    return [validate_scenario(sc, specification, formalization) for sc in scenarios]
