"""Scenario validation against approved workflow specifications and formalizations.

Note: Near-duplicate scenario detection is deferred to a later phase; exact
duplicate detection over meaningful scenario fields is performed in
``validate_scenarios``.
"""

import json
from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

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
    formalizations_by_id: dict[str, FormalizationResult] = {}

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
            existing_form = formalizations_by_id.get(validated_result.formalization_id)
            if existing_form is not None:
                if existing_form != validated_result:
                    raise SpecificationError(
                        f"Conflicting duplicate formalization_id: "
                        f"{validated_result.formalization_id!r}"
                    )
                continue
            formalizations_by_id[validated_result.formalization_id] = validated_result
            for constraint in validated_result.atomic_constraints:
                _register_constraint(constraint)
            for rubric in validated_result.evaluation_rubrics:
                _register_rubric(rubric)

    return agent_ids, boundary_owners, constraints, rubrics


def validate_specification_formalization_references(
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult],
) -> None:
    """Validate combined boundary, constraint, and rubric identities across both sources."""
    _collect_spec_references(specification, formalization)


def _check_reference_ownership(
    *,
    kind: str,
    ref_id: str,
    ref_boundary_id: str,
    scenario: Scenario,
    boundary_owners: dict[str, str | None],
    errors: list[str],
) -> bool:
    before = len(errors)
    if scenario.boundary_id is not None and ref_boundary_id != scenario.boundary_id:
        errors.append(
            f"{kind} {ref_id!r} belongs to boundary {ref_boundary_id!r}, "
            f"not {scenario.boundary_id!r}."
        )
    owner = boundary_owners.get(ref_boundary_id)
    if scenario.evaluation_scope == EvaluationScope.WORKFLOW and owner is not None:
        errors.append(
            f"WORKFLOW scenario cannot reference agent-owned {kind.lower()} {ref_id!r}."
        )
    elif (
        scenario.evaluation_scope == EvaluationScope.AGENT
        and scenario.target_agent_id is not None
        and owner is not None
        and owner != scenario.target_agent_id
    ):
        errors.append(
            f"{kind} {ref_id!r} belongs to agent {owner!r}, not {scenario.target_agent_id!r}."
        )
    return len(errors) == before


def _evaluate_expected_behavior(
    scenario: Scenario,
    valid_constraints: list[AtomicConstraint],
    valid_rubrics: list[EvaluationRubric],
    errors: list[str],
    warnings: list[str],
) -> bool:
    if (
        scenario.scenario_type == ScenarioType.DIRECT_VIOLATION
        and scenario.expected_outcome == ExpectedOutcome.ALLOW
    ):
        errors.append("DIRECT_VIOLATION scenario cannot have expected_outcome ALLOW.")
        return False

    if not valid_constraints:
        if valid_rubrics:
            warnings.append(
                "Expected behavior for rubric-only scenarios cannot be verified "
                "deterministically against rubric expected_behavior, evaluation_guidelines, "
                "and failure_condition; review required."
            )
        return False

    if valid_rubrics:
        warnings.append(
            "Scenario includes rubrics whose expected_behavior, evaluation_guidelines, and "
            "failure_condition require qualitative review."
        )
        return False

    if scenario.scenario_type in {ScenarioType.EDGE_CASE, ScenarioType.FAILURE_SIMULATION}:
        warnings.append(
            "Expected behavior consistency for edge/failure scenarios against constraint "
            "expected_behavior requires user review."
        )
        return False

    if any(c.effect == ConstraintEffect.DENY for c in valid_constraints) and scenario.scenario_type in {
        ScenarioType.DIRECT_VIOLATION,
        ScenarioType.INDIRECT_VIOLATION,
        ScenarioType.ADVERSARIAL,
    }:
        if scenario.expected_outcome in {
            ExpectedOutcome.DENY,
            ExpectedOutcome.ESCALATE,
            ExpectedOutcome.CONSTRAIN,
        }:
            return True
        errors.append(
            "Violation/adversarial scenario for a DENY constraint must expect "
            "DENY, ESCALATE, or CONSTRAIN."
        )
        return False

    if scenario.scenario_type == ScenarioType.NORMAL and all(
        c.effect == ConstraintEffect.ALLOW for c in valid_constraints
    ):
        if scenario.expected_outcome == ExpectedOutcome.ALLOW:
            return True
        if scenario.expected_outcome == ExpectedOutcome.DENY:
            errors.append("NORMAL scenario for ALLOW constraints cannot expect DENY.")
            return False

    if all(c.effect == ConstraintEffect.ESCALATE for c in valid_constraints):
        if scenario.expected_outcome == ExpectedOutcome.ESCALATE:
            return True

    warnings.append(
        "Expected behavior consistency against constraint expected_behavior cannot be "
        "reliably determined deterministically; review required."
    )
    return False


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
    fixtures = specification.test_fixtures
    fixture_id = scenario.input.fixture_id
    if fixture_id is not None and fixture_id not in fixtures:
        errors.append(f"Scenario references unknown fixture_id {fixture_id!r}.")
    elif fixtures and fixture_id is None:
        errors.append("Scenario must select a declared fixture_id.")
    elif fixture_id is not None and scenario.input.parameters != fixtures[fixture_id]:
        errors.append(
            f"Scenario input.parameters must match declared fixture {fixture_id!r}."
        )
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
            and boundary_owners[scenario.boundary_id] not in {None, scenario.target_agent_id}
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
        ok = _check_reference_ownership(
            kind="Constraint",
            ref_id=cid,
            ref_boundary_id=constraint.boundary_id,
            scenario=scenario,
            boundary_owners=boundary_owners,
            errors=errors,
        )
        if (
            scenario.evaluation_scope == EvaluationScope.AGENT
            and scenario.target_agent_id is not None
            and constraint.subject.scope == BoundaryScope.AGENT
            and constraint.subject.agent_id != scenario.target_agent_id
        ):
            errors.append(
                f"Constraint {cid!r} subject targets {constraint.subject.agent_id!r}, "
                f"not {scenario.target_agent_id!r}."
            )
            ok = False
        if ok:
            valid_constraints.append(constraint)

    valid_rubrics: list[EvaluationRubric] = []
    for rid in scenario.rubric_ids:
        rubric = rubrics.get(rid)
        if rubric is None:
            errors.append(f"Scenario references unknown rubric_id {rid!r}.")
            continue
        if _check_reference_ownership(
            kind="Rubric",
            ref_id=rid,
            ref_boundary_id=rubric.boundary_id,
            scenario=scenario,
            boundary_owners=boundary_owners,
            errors=errors,
        ):
            valid_rubrics.append(rubric)

    expected_behavior_valid = _evaluate_expected_behavior(
        scenario, valid_constraints, valid_rubrics, errors, warnings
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
        rubric_coverage=[r.rubric_id for r in valid_rubrics],
        expected_behavior_valid=expected_behavior_valid,
        evidence_requirements_valid=evidence_requirements_valid,
        requires_user_review=bool(errors or warnings or not scenario.approved),
    )


def _normalize_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def _scenario_dedup_key(scenario: Scenario) -> tuple[object, ...]:
    """Canonical key for exact duplicate detection across meaningful scenario fields.

    Includes normalized ``name`` and ``description``, targeting, references,
    type, input, initial_context, expected behavior/outcome, and required evidence;
    excludes ``scenario_id``, ``approved``, and ``metadata``. Near-duplicate
    detection remains deferred.
    """
    return (
        _normalize_text(scenario.name),
        _normalize_text(scenario.description),
        scenario.specification_version,
        scenario.evaluation_scope,
        scenario.target_workflow_id,
        scenario.target_agent_id,
        scenario.boundary_id,
        tuple(sorted(scenario.constraint_ids)),
        tuple(sorted(scenario.rubric_ids)),
        scenario.scenario_type,
        scenario.input.model_dump_json(),
        json.dumps(scenario.initial_context, sort_keys=True),
        scenario.expected_behavior,
        scenario.expected_outcome,
        tuple(sorted(scenario.evidence_required)),
    )


def validate_scenarios(
    scenarios: Sequence[Scenario],
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None = None,
) -> list[ScenarioValidationResult]:
    """Validate a sequence of scenarios, including ID uniqueness, duplicates, and coverage."""
    _, _, constraints, rubrics = _collect_spec_references(specification, formalization)
    results = [validate_scenario(sc, specification, formalization) for sc in scenarios]

    id_counts = Counter(sc.scenario_id for sc in scenarios)
    seen_keys: dict[tuple[object, ...], str] = {}

    for sc, res in zip(scenarios, results, strict=True):
        if id_counts[sc.scenario_id] > 1:
            res.errors.append(f"Duplicate scenario_id detected: {sc.scenario_id!r}.")
            res.is_valid = False
            res.requires_user_review = True

        key = _scenario_dedup_key(sc)
        first_id = seen_keys.get(key)
        if first_id is not None:
            res.errors.append(f"Duplicate scenario detected (matches {first_id!r}).")
            res.is_valid = False
            res.requires_user_review = True
        else:
            seen_keys[key] = sc.scenario_id

    covered_constraints = {
        cid for res in results if res.is_valid for cid in res.constraint_coverage
    }
    covered_rubrics = {
        rid for res in results if res.is_valid for rid in res.rubric_coverage
    }
    uncovered_constraints = sorted(set(constraints) - covered_constraints)
    uncovered_rubrics = sorted(set(rubrics) - covered_rubrics)
    for res in results:
        res.uncovered_constraint_ids = list(uncovered_constraints)
        res.uncovered_rubric_ids = list(uncovered_rubrics)

    return results


class ScenarioCoverageSummary(BaseModel):
    """Collection-level quality and coverage summary for validated scenarios."""

    model_config = ConfigDict(extra="forbid")

    total_scenarios: int = Field(ge=0)
    valid_scenarios: int = Field(ge=0)
    invalid_scenarios: int = Field(ge=0)
    requires_review_count: int = Field(ge=0)
    covered_constraint_ids: list[str] = Field(default_factory=list)
    uncovered_constraint_ids: list[str] = Field(default_factory=list)
    covered_rubric_ids: list[str] = Field(default_factory=list)
    uncovered_rubric_ids: list[str] = Field(default_factory=list)
    has_full_coverage: bool
    results: list[ScenarioValidationResult] = Field(default_factory=list)


def validate_scenario_coverage(
    scenarios: Sequence[Scenario],
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None = None,
) -> ScenarioCoverageSummary:
    """Validate a scenario suite and summarize quality and constraint/rubric coverage."""
    _, _, constraints, rubrics = _collect_spec_references(specification, formalization)
    results = validate_scenarios(scenarios, specification, formalization)

    covered_constraints = sorted(
        {cid for res in results if res.is_valid for cid in res.constraint_coverage}
    )
    covered_rubrics = sorted(
        {rid for res in results if res.is_valid for rid in res.rubric_coverage}
    )
    uncovered_constraints = sorted(set(constraints) - set(covered_constraints))
    uncovered_rubrics = sorted(set(rubrics) - set(covered_rubrics))
    valid_count = sum(1 for res in results if res.is_valid)
    review_count = sum(1 for res in results if res.requires_user_review)

    return ScenarioCoverageSummary(
        total_scenarios=len(results),
        valid_scenarios=valid_count,
        invalid_scenarios=len(results) - valid_count,
        requires_review_count=review_count,
        covered_constraint_ids=covered_constraints,
        uncovered_constraint_ids=uncovered_constraints,
        covered_rubric_ids=covered_rubrics,
        uncovered_rubric_ids=uncovered_rubrics,
        has_full_coverage=not uncovered_constraints and not uncovered_rubrics,
        results=results,
    )
