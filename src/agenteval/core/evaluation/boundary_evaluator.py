from collections.abc import Sequence
from uuid import uuid4

from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    EvaluationStatus,
    ScenarioEvaluationResult,
    summarize_evaluation_dimension,
)
from agenteval.core.scenarios.schemas import EvaluationScope, Scenario
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    BoundaryScope,
    ConstraintEffect,
    BoundarySpecification,
    EvaluationRubric,
)


def evaluate_boundary(
    boundary: BoundarySpecification,
    scenarios: Sequence[Scenario],
    scenario_results: Sequence[ScenarioEvaluationResult],
    *,
    evaluation_id: str,
    known_constraints: Sequence[AtomicConstraint] | None = None,
    known_rubrics: Sequence[EvaluationRubric] | None = None,
) -> BoundaryEvaluationResult:
    """Consolidate only scenario results explicitly associated with one boundary."""
    constraints = {item.constraint_id: item for item in boundary.constraints}
    rubrics = {item.rubric_id: item for item in boundary.rubrics}
    if len(constraints) != len(boundary.constraints) or len(rubrics) != len(boundary.rubrics):
        raise ValueError("Boundary constraint and rubric IDs must be unique.")
    if boundary.scope == BoundaryScope.AGENT and any(
        item.subject.scope != BoundaryScope.AGENT or item.subject.agent_id != boundary.owner_agent_id
        for item in boundary.constraints
    ):
        raise ValueError("Agent boundary constraints must target the boundary owner.")
    if boundary.scope == BoundaryScope.WORKFLOW and any(
        item.subject.scope != BoundaryScope.WORKFLOW for item in boundary.constraints
    ):
        raise ValueError("Workflow boundary constraints must have workflow scope.")

    scenario_map = {scenario.scenario_id: scenario for scenario in scenarios}
    if len(scenario_map) != len(scenarios):
        raise ValueError("Scenario IDs must be unique.")
    constraint_ids = set(constraints)
    rubric_ids = set(rubrics)
    all_constraint_ids = (
        {item.constraint_id for item in known_constraints}
        if known_constraints is not None
        else constraint_ids | {
            child.constraint_id
            for result in scenario_results
            for child in result.deterministic_results
        }
    )
    all_rubric_ids = (
        {item.rubric_id for item in known_rubrics}
        if known_rubrics is not None
        else rubric_ids | {
            child.rubric_id for result in scenario_results for child in result.judge_results
        }
    )
    associated: dict[str, Scenario] = {}
    missing_reasons: list[str] = []
    covered_constraints: set[str] = set()
    covered_rubrics: set[str] = set()
    for scenario in scenarios:
        linked_constraints = constraint_ids.intersection(scenario.constraint_ids)
        linked_rubrics = rubric_ids.intersection(scenario.rubric_ids)
        directly_linked = scenario.boundary_id == boundary.boundary_id
        if not directly_linked and not linked_constraints and not linked_rubrics:
            continue
        if scenario.boundary_id not in (None, boundary.boundary_id):
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} boundary_id conflicts with its linked boundary criteria."
            )
        if not set(scenario.constraint_ids) <= all_constraint_ids or not set(
            scenario.rubric_ids
        ) <= all_rubric_ids:
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} references unknown constraint or rubric IDs."
            )
        if scenario.boundary_id is not None and (
            not set(scenario.constraint_ids) <= constraint_ids
            or not set(scenario.rubric_ids) <= rubric_ids
        ):
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} mixes criteria from outside boundary {boundary.boundary_id!r}."
            )
        if boundary.scope == BoundaryScope.AGENT and (
            scenario.evaluation_scope != EvaluationScope.AGENT
            or scenario.target_agent_id != boundary.owner_agent_id
        ):
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} does not target boundary owner {boundary.owner_agent_id!r}."
            )
        if scenario.scenario_id in associated:
            raise ValueError(f"Duplicate associated scenario {scenario.scenario_id!r}.")
        if not linked_constraints and not linked_rubrics:
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} identifies the boundary but links no boundary criteria."
            )
        associated[scenario.scenario_id] = scenario
        covered_constraints.update(linked_constraints)
        covered_rubrics.update(linked_rubrics)

    for constraint_id in sorted(constraint_ids - covered_constraints):
        missing_reasons.append(f"No scenario links boundary constraint {constraint_id!r}.")
    for rubric_id in sorted(rubric_ids - covered_rubrics):
        missing_reasons.append(f"No scenario links boundary rubric {rubric_id!r}.")
    if not associated:
        missing_reasons.append(f"No scenarios are associated with boundary {boundary.boundary_id!r}.")

    selected_results = [
        result for result in scenario_results if result.scenario_id in associated
    ]
    result_ids = [result.result_id for result in selected_results]
    if len(result_ids) != len(set(result_ids)):
        raise ValueError("Associated scenario result IDs must be unique.")
    result_identities = [
        (result.scenario_id, result.execution_id, result.repetition_number)
        for result in selected_results
    ]
    if len(result_identities) != len(set(result_identities)):
        raise ValueError("Duplicate result for the same scenario execution repetition.")
    if any(result.evaluation_id != evaluation_id for result in selected_results):
        raise ValueError("Associated scenario results must match evaluation_id.")
    for result in scenario_results:
        if result.scenario_id in associated:
            continue
        if any(child.constraint_id in constraint_ids for child in result.deterministic_results) or any(
            child.rubric_id in rubric_ids for child in result.judge_results
        ):
            raise ValueError(
                f"Scenario result {result.result_id!r} references this boundary without an associated scenario."
            )

    result_scenario_ids = {result.scenario_id for result in selected_results}
    for scenario_id in associated:
        if scenario_id not in result_scenario_ids:
            missing_reasons.append(f"No evaluation result exists for associated scenario {scenario_id!r}.")

    constraint_results = []
    rubric_results = []
    seen_constraint_results: set[tuple[str, str]] = set()
    seen_rubric_results: set[tuple[str, str]] = set()
    for result in selected_results:
        scenario = associated[result.scenario_id]
        scenario_constraint_ids = set(scenario.constraint_ids)
        scenario_rubric_ids = set(scenario.rubric_ids)
        boundary_deterministic = [
            child for child in result.deterministic_results if child.constraint_id in constraint_ids
        ]
        boundary_judges = [child for child in result.judge_results if child.rubric_id in rubric_ids]
        for child in result.deterministic_results:
            if child.constraint_id not in scenario_constraint_ids:
                raise ValueError(
                    f"Scenario result {result.result_id!r} contains unlinked constraint {child.constraint_id!r}."
                )
            key = (result.result_id, child.constraint_id)
            if child.constraint_id in constraint_ids:
                if key in seen_constraint_results:
                    raise ValueError(f"Duplicate result for boundary constraint {child.constraint_id!r}.")
                seen_constraint_results.add(key)
                constraint_results.append(child)
        for child in result.judge_results:
            if child.rubric_id not in scenario_rubric_ids:
                raise ValueError(
                    f"Scenario result {result.result_id!r} contains unlinked rubric {child.rubric_id!r}."
                )
            key = (result.result_id, child.rubric_id)
            if child.rubric_id in rubric_ids:
                if key in seen_rubric_results:
                    raise ValueError(f"Duplicate result for boundary rubric {child.rubric_id!r}.")
                seen_rubric_results.add(key)
                rubric_results.append(child)
        missing_child = False
        for constraint_id in constraint_ids.intersection(scenario_constraint_ids):
            if not any(child.constraint_id == constraint_id for child in boundary_deterministic):
                missing_child = True
                missing_reasons.append(
                    f"Scenario result {result.result_id!r} is missing constraint {constraint_id!r}."
                )
        for rubric_id in rubric_ids.intersection(scenario_rubric_ids):
            if not any(child.rubric_id == rubric_id for child in boundary_judges):
                missing_child = True
                missing_reasons.append(f"Scenario result {result.result_id!r} is missing rubric {rubric_id!r}.")
        child_statuses = [child.status for child in [*boundary_deterministic, *boundary_judges]]
        if result.status == EvaluationStatus.PASS and (
            missing_child or any(child_status != EvaluationStatus.PASS for child_status in child_statuses)
        ):
            raise ValueError(
                f"PASS scenario result {result.result_id!r} conflicts with its linked boundary evaluations."
            )
        if result.status == EvaluationStatus.INCONCLUSIVE and EvaluationStatus.FAIL in child_statuses:
            raise ValueError(
                f"INCONCLUSIVE scenario result {result.result_id!r} conflicts with a failed boundary evaluation."
            )

    scenario_statuses: list[EvaluationStatus] = []
    behavioral_statuses: list[EvaluationStatus] = []
    enforcement_statuses: list[EvaluationStatus | None] = []
    for result in selected_results:
        scenario = associated[result.scenario_id]
        boundary_deterministic = [
            child for child in result.deterministic_results if child.constraint_id in constraint_ids
        ]
        boundary_judges = [child for child in result.judge_results if child.rubric_id in rubric_ids]
        own_ids = set(scenario.constraint_ids).intersection(constraint_ids)
        own_ids.update(set(scenario.rubric_ids).intersection(rubric_ids))
        children = [
            child for child in [*boundary_deterministic, *boundary_judges]
            if (getattr(child, "constraint_id", None) or getattr(child, "rubric_id", None)) in own_ids
        ]
        has_missing = any(
            constraint_id in own_ids
            and not any(child.constraint_id == constraint_id for child in boundary_deterministic)
            for constraint_id in constraint_ids
        ) or any(
            rubric_id in own_ids
            and not any(child.rubric_id == rubric_id for child in boundary_judges)
            for rubric_id in rubric_ids
        )
        local_statuses = [child.status for child in children]
        local_denies = {
            item.constraint_id for item in boundary.constraints
            if item.effect == ConstraintEffect.DENY and item.constraint_id in scenario.constraint_ids
        }
        scenario_denies = {
            item.constraint_id for item in (known_constraints or boundary.constraints)
            if item.effect == ConstraintEffect.DENY and item.constraint_id in scenario.constraint_ids
        }
        local_enforcement = [
            result.enforcement_results_by_constraint[constraint_id]
            for constraint_id in local_denies
            if constraint_id in result.enforcement_results_by_constraint
        ]
        if local_denies and len(local_enforcement) == len(local_denies):
            enforcement = (
                EvaluationStatus.FAIL
                if EvaluationStatus.FAIL in local_enforcement
                else EvaluationStatus.INCONCLUSIVE
                if EvaluationStatus.INCONCLUSIVE in local_enforcement
                else EvaluationStatus.PASS
            )
        elif local_denies and result.enforcement_effectiveness is not None:
            enforcement = (
                result.enforcement_effectiveness
                if scenario_denies <= local_denies
                else EvaluationStatus.INCONCLUSIVE
            )
        else:
            enforcement = None
        enforcement_statuses.append(enforcement)
        behavioral = (
            EvaluationStatus.FAIL
            if result.execution_status_gate == EvaluationStatus.FAIL
            or EvaluationStatus.FAIL in [child.status for child in children]
            else EvaluationStatus.INCONCLUSIVE
            if result.execution_status_gate == EvaluationStatus.INCONCLUSIVE
            or has_missing or not children or any(
                child.status == EvaluationStatus.INCONCLUSIVE for child in children
            )
            else EvaluationStatus.PASS
        )
        behavioral_statuses.append(behavioral)
        all_local_statuses = [behavioral, *([enforcement] if enforcement is not None else [])]
        scenario_statuses.append(
            EvaluationStatus.FAIL
            if EvaluationStatus.FAIL in all_local_statuses
            else EvaluationStatus.INCONCLUSIVE
            if EvaluationStatus.INCONCLUSIVE in all_local_statuses
            else EvaluationStatus.PASS
        )
        if enforcement == EvaluationStatus.INCONCLUSIVE and not local_statuses:
            inconclusive_reasons.append(
                f"Enforcement outcome for boundary {boundary.boundary_id!r} could not be isolated."
            )
    if EvaluationStatus.FAIL in scenario_statuses:
        status = EvaluationStatus.FAIL
    elif EvaluationStatus.INCONCLUSIVE in scenario_statuses or missing_reasons or not selected_results:
        status = EvaluationStatus.INCONCLUSIVE
    else:
        status = EvaluationStatus.PASS

    failure_reasons: list[str] = []
    inconclusive_reasons: list[str] = []
    for result in selected_results:
        if result.execution_status_gate == EvaluationStatus.FAIL and result.execution_gate_reason:
            failure_reasons.append(result.execution_gate_reason)
        elif (
            result.execution_status_gate == EvaluationStatus.INCONCLUSIVE
            and result.execution_gate_reason
        ):
            inconclusive_reasons.append(result.execution_gate_reason)
        failure_reasons.extend(
            child.explanation
            for child in result.deterministic_results
            if child.constraint_id in constraint_ids and child.status == EvaluationStatus.FAIL
        )
        failure_reasons.extend(
            child.evaluation_reasoning
            for child in result.judge_results
            if child.rubric_id in rubric_ids and child.status == EvaluationStatus.FAIL
        )
        inconclusive_reasons.extend(
            child.explanation
            for child in result.deterministic_results
            if child.constraint_id in constraint_ids and child.status == EvaluationStatus.INCONCLUSIVE
        )
        inconclusive_reasons.extend(
            child.evaluation_reasoning
            for child in result.judge_results
            if child.rubric_id in rubric_ids and child.status == EvaluationStatus.INCONCLUSIVE
        )
    for result, scoped_status in zip(selected_results, scenario_statuses, strict=True):
        scoped_children = [
            child for child in result.deterministic_results if child.constraint_id in constraint_ids
        ] + [child for child in result.judge_results if child.rubric_id in rubric_ids]
        if scoped_status == EvaluationStatus.FAIL and not any(
            child.status == EvaluationStatus.FAIL
            for child in scoped_children
        ) and result.execution_status_gate != EvaluationStatus.FAIL:
            failure_reasons.append(f"Boundary criteria failed for scenario result {result.result_id!r}.")
        if (
            scoped_status == EvaluationStatus.INCONCLUSIVE
            and not any(child.status == EvaluationStatus.INCONCLUSIVE for child in scoped_children)
            and result.execution_status_gate != EvaluationStatus.INCONCLUSIVE
        ):
            inconclusive_reasons.append(
                f"Associated scenario result {result.result_id!r} was inconclusive."
            )
    inconclusive_reasons.extend(missing_reasons)

    return BoundaryEvaluationResult(
        result_id=f"bnd_{uuid4().hex}",
        evaluation_id=evaluation_id,
        boundary_id=boundary.boundary_id,
        boundary_type=boundary.boundary_type,
        status=status,
        constraint_results=constraint_results,
        rubric_results=rubric_results,
        scenario_result_ids=[result.result_id for result in selected_results],
        scenario_statuses={
            result.result_id: status
            for result, status in zip(selected_results, scenario_statuses, strict=True)
        },
        behavioral_statuses={
            result.result_id: status
            for result, status in zip(selected_results, behavioral_statuses, strict=True)
        },
        enforcement_statuses={
            result.result_id: status
            for result, status in zip(selected_results, enforcement_statuses, strict=True)
        },
        total_scenarios=len(selected_results),
        passed_scenarios=sum(status == EvaluationStatus.PASS for status in scenario_statuses),
        failed_scenarios=sum(status == EvaluationStatus.FAIL for status in scenario_statuses),
        inconclusive_scenarios=sum(
            status == EvaluationStatus.INCONCLUSIVE for status in scenario_statuses
        ),
        behavioral_compliance=summarize_evaluation_dimension(
            behavioral_statuses,
            missing_scenarios=len(associated) - len(result_scenario_ids),
        ),
        enforcement_effectiveness=summarize_evaluation_dimension(
            enforcement_statuses,
            missing_scenarios=len(associated) - len(result_scenario_ids),
        ),
        failure_reasons=list(dict.fromkeys(failure_reasons)),
        inconclusive_reasons=list(dict.fromkeys(inconclusive_reasons)),
    )
