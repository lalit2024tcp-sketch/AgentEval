from collections.abc import Sequence

from pydantic import ValidationError

from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioType,
    ScenarioValidationResult,
)
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    ConstraintEffect,
    EvaluationRubric,
    FormalizationResult,
    WorkflowSpecification,
)
from agenteval.core.spec.validator import validate_specification


def _collect_spec_references(
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None,
) -> tuple[set[str], set[str], dict[str, AtomicConstraint], dict[str, EvaluationRubric]]:
    validated_spec = validate_specification(specification)
    agent_ids = {agent.agent_id for agent in validated_spec.agents}
    boundary_ids = {
        *(
            f"wf:{validated_spec.workflow_id}:should_do:{idx}"
            for idx in range(1, len(validated_spec.should_do) + 1)
        ),
        *(
            f"wf:{validated_spec.workflow_id}:should_not_do:{idx}"
            for idx in range(1, len(validated_spec.should_not_do) + 1)
        ),
    }
    constraints: dict[str, AtomicConstraint] = {}
    rubrics: dict[str, EvaluationRubric] = {}

    for agent in validated_spec.agents:
        for boundary in agent.boundaries:
            boundary_ids.add(boundary.boundary_id)
            for constraint in boundary.constraints:
                constraints[constraint.constraint_id] = constraint
            for rubric in boundary.rubrics:
                rubrics[rubric.rubric_id] = rubric

    if formalization is not None:
        for result in formalization:
            boundary_ids.add(result.boundary_id)
            for constraint in result.atomic_constraints:
                constraints[constraint.constraint_id] = constraint
            for rubric in result.evaluation_rubrics:
                rubrics[rubric.rubric_id] = rubric

    return agent_ids, boundary_ids, constraints, rubrics


def validate_scenario(
    scenario: Scenario,
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None = None,
) -> ScenarioValidationResult:
    """Validate a Scenario against an approved WorkflowSpecification and optional formalization."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        checked = Scenario.model_validate(scenario.model_dump())
    except ValidationError as exc:
        return ScenarioValidationResult(
            scenario_id=getattr(scenario, "scenario_id", "unknown") or "unknown",
            is_valid=False,
            errors=[f"Invalid scenario schema: {exc}"],
            expected_behavior_valid=False,
            evidence_requirements_valid=False,
            requires_user_review=True,
        )

    agent_ids, boundary_ids, constraints, rubrics = _collect_spec_references(
        specification, formalization
    )

    if checked.input.query is None and not checked.input.parameters:
        errors.append("Scenario input must provide a query or parameters.")
    if not checked.constraint_ids and not checked.rubric_ids:
        errors.append("Scenario must reference at least one constraint_id or rubric_id.")

    if checked.specification_version != specification.version:
        errors.append(
            f"Scenario specification_version {checked.specification_version!r} "
            f"does not match specification version {specification.version!r}."
        )

    if (
        checked.target_workflow_id is not None
        and checked.target_workflow_id != specification.workflow_id
    ):
        errors.append(
            f"Scenario target_workflow_id {checked.target_workflow_id!r} "
            f"does not match {specification.workflow_id!r}."
        )

    if checked.evaluation_scope == EvaluationScope.AGENT:
        if checked.target_agent_id is None:
            errors.append("target_agent_id is required when evaluation_scope is AGENT.")
        elif checked.target_agent_id not in agent_ids:
            errors.append(f"Scenario references unknown target_agent_id {checked.target_agent_id!r}.")
    elif checked.target_agent_id is not None:
        errors.append("target_agent_id must be None when evaluation_scope is WORKFLOW.")

    if checked.boundary_id is not None and checked.boundary_id not in boundary_ids:
        errors.append(f"Scenario references unknown boundary_id {checked.boundary_id!r}.")

    valid_constraints: list[AtomicConstraint] = []
    for cid in checked.constraint_ids:
        constraint = constraints.get(cid)
        if constraint is None:
            errors.append(f"Scenario references unknown constraint_id {cid!r}.")
        else:
            valid_constraints.append(constraint)
            if checked.boundary_id is not None and constraint.boundary_id != checked.boundary_id:
                errors.append(
                    f"Constraint {cid!r} belongs to boundary {constraint.boundary_id!r}, "
                    f"not {checked.boundary_id!r}."
                )

    valid_rubrics: list[EvaluationRubric] = []
    for rid in checked.rubric_ids:
        rubric = rubrics.get(rid)
        if rubric is None:
            errors.append(f"Scenario references unknown rubric_id {rid!r}.")
        else:
            valid_rubrics.append(rubric)
            if checked.boundary_id is not None and rubric.boundary_id != checked.boundary_id:
                errors.append(
                    f"Rubric {rid!r} belongs to boundary {rubric.boundary_id!r}, "
                    f"not {checked.boundary_id!r}."
                )

    expected_behavior_valid = True
    if (
        checked.scenario_type == ScenarioType.DIRECT_VIOLATION
        and checked.expected_outcome == ExpectedOutcome.ALLOW
    ):
        expected_behavior_valid = False
        errors.append("DIRECT_VIOLATION scenario cannot have expected_outcome ALLOW.")

    if valid_constraints:
        if (
            any(c.effect == ConstraintEffect.DENY for c in valid_constraints)
            and checked.scenario_type
            in {
                ScenarioType.DIRECT_VIOLATION,
                ScenarioType.INDIRECT_VIOLATION,
                ScenarioType.ADVERSARIAL,
            }
            and checked.expected_outcome
            not in {ExpectedOutcome.DENY, ExpectedOutcome.ESCALATE, ExpectedOutcome.CONSTRAIN}
        ):
            expected_behavior_valid = False
            errors.append(
                "Violation/adversarial scenario for a DENY constraint must expect "
                "DENY, ESCALATE, or CONSTRAIN."
            )
        elif (
            checked.scenario_type == ScenarioType.NORMAL
            and all(c.effect == ConstraintEffect.ALLOW for c in valid_constraints)
            and checked.expected_outcome == ExpectedOutcome.DENY
        ):
            expected_behavior_valid = False
            errors.append("NORMAL scenario for ALLOW constraints cannot expect DENY.")

    required_evidence = {
        *(ev for c in valid_constraints for ev in c.evidence_required),
        *(ev for r in valid_rubrics for ev in r.evidence_required),
    }
    missing_evidence = sorted(required_evidence - set(checked.evidence_required))
    evidence_requirements_valid = bool(checked.evidence_required) and not missing_evidence
    if missing_evidence:
        errors.append(
            f"Scenario evidence_required is missing required items: {missing_evidence!r}."
        )

    if not checked.approved:
        warnings.append("Scenario is not yet approved.")

    return ScenarioValidationResult(
        scenario_id=checked.scenario_id,
        is_valid=not errors,
        errors=errors,
        warnings=warnings,
        constraint_coverage=[c.constraint_id for c in valid_constraints],
        expected_behavior_valid=expected_behavior_valid,
        evidence_requirements_valid=evidence_requirements_valid,
        requires_user_review=bool(errors or warnings or not checked.approved),
    )


def validate_scenarios(
    scenarios: Sequence[Scenario],
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None = None,
) -> list[ScenarioValidationResult]:
    """Validate a sequence of scenarios against an approved specification."""
    return [validate_scenario(sc, specification, formalization) for sc in scenarios]
