from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from typing import Any

from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    EvaluationReport,
    EvaluationStatus,
    ScenarioEvaluationResult,
    UntestedRule,
    summarize_evaluation_dimension,
    validate_evaluation_references,
)
from agenteval.core.observability.schemas import ObservabilityReport
from agenteval.core.spec.schemas import AcceptedFormalizationFinding, ConstraintSeverity


def aggregate_evaluation(
    *,
    evaluation_id: str,
    workflow_id: str,
    started_at: datetime,
    completed_at: datetime,
    scenario_results: Sequence[ScenarioEvaluationResult],
    boundary_results: Sequence[BoundaryEvaluationResult],
    observability_report: ObservabilityReport,
    expected_scenario_repetitions: Collection[tuple[str, int]],
    expected_boundary_ids: Collection[str],
    accepted_findings: Sequence[AcceptedFormalizationFinding] = (),
    untested_rules: Sequence[UntestedRule] = (),
    model_information: Mapping[str, Any] | None = None,
    execution_metadata: Mapping[str, Any] | None = None,
) -> EvaluationReport:
    """Build the overall report without averaging or discarding any failed verdict."""
    expected_runs = set(expected_scenario_repetitions)
    expected_boundaries = set(expected_boundary_ids)
    if len(expected_runs) != len(expected_scenario_repetitions):
        raise ValueError("Expected scenario/repetition pairs must be unique.")
    if len(expected_boundaries) != len(expected_boundary_ids):
        raise ValueError("Expected boundary IDs must be unique.")
    if observability_report.evaluation_id != evaluation_id:
        raise ValueError("ObservabilityReport evaluation_id must match evaluation_id.")

    actual_runs = [(item.scenario_id, item.repetition_number) for item in scenario_results]
    if len(actual_runs) != len(set(actual_runs)):
        raise ValueError("Duplicate scenario/repetition evaluation results.")
    if any(item.evaluation_id != evaluation_id for item in scenario_results):
        raise ValueError("ScenarioEvaluationResult evaluation_id must match evaluation_id.")
    unexpected_runs = set(actual_runs) - expected_runs
    if unexpected_runs:
        raise ValueError(f"Unexpected scenario/repetition results: {sorted(unexpected_runs)}.")

    boundary_ids = [item.boundary_id for item in boundary_results]
    if len(boundary_ids) != len(set(boundary_ids)):
        raise ValueError("Duplicate BoundaryEvaluationResult for a boundary.")
    if any(item.evaluation_id != evaluation_id for item in boundary_results):
        raise ValueError("BoundaryEvaluationResult evaluation_id must match evaluation_id.")
    unexpected_boundaries = set(boundary_ids) - expected_boundaries
    if unexpected_boundaries:
        raise ValueError(f"Unexpected boundary results: {sorted(unexpected_boundaries)}.")
    deterministic_by_id = {}
    judge_by_id = {}
    for result in scenario_results:
        for child in result.deterministic_results:
            if child.result_id in deterministic_by_id or child.result_id in judge_by_id:
                raise ValueError(f"Duplicate child result ID {child.result_id!r}.")
            deterministic_by_id[child.result_id] = child
        for child in result.judge_results:
            if child.result_id in judge_by_id or child.result_id in deterministic_by_id:
                raise ValueError(f"Duplicate child result ID {child.result_id!r}.")
            judge_by_id[child.result_id] = child

    included_child_ids: set[str] = set()
    scenario_by_id = {item.result_id: item for item in scenario_results}
    for boundary in boundary_results:
        validate_evaluation_references(
            boundary,
            known_evaluation_ids=[evaluation_id],
            authoritative_scenario_results=scenario_results,
        )
        for child in boundary.constraint_results:
            if deterministic_by_id.get(child.result_id) != child:
                raise ValueError(f"Boundary references unknown or altered constraint result {child.result_id!r}.")
            if child.result_id in included_child_ids:
                raise ValueError(f"Child result {child.result_id!r} is assigned to multiple boundaries.")
            included_child_ids.add(child.result_id)
        for child in boundary.rubric_results:
            if judge_by_id.get(child.result_id) != child:
                raise ValueError(f"Boundary references unknown or altered rubric result {child.result_id!r}.")
            if child.result_id in included_child_ids:
                raise ValueError(f"Child result {child.result_id!r} is assigned to multiple boundaries.")
            included_child_ids.add(child.result_id)
        expected_status = (
            EvaluationStatus.FAIL
            if (
                EvaluationStatus.FAIL in boundary.scenario_statuses.values()
                if boundary.scenario_statuses else boundary.failed_scenarios > 0
            )
            else EvaluationStatus.INCONCLUSIVE
            if (
                EvaluationStatus.INCONCLUSIVE in boundary.scenario_statuses.values()
                if boundary.scenario_statuses else boundary.inconclusive_scenarios > 0
            )
            or boundary.behavioral_compliance.missing_scenarios
            or boundary.enforcement_effectiveness.missing_scenarios
            or boundary.inconclusive_reasons
            else EvaluationStatus.PASS
        )
        if boundary.status != expected_status:
            raise ValueError(
                f"Boundary status for {boundary.boundary_id!r} conflicts with its referenced scenarios and reasons."
            )

    for result in scenario_results:
        child_statuses = [
            *(item.status for item in result.deterministic_results),
            *(item.status for item in result.judge_results),
        ]
        dimension_statuses = [result.behavioral_compliance]
        if result.enforcement_effectiveness is not None:
            dimension_statuses.append(result.enforcement_effectiveness)
        if result.status == EvaluationStatus.PASS and (
            not child_statuses
            or result.failure_reasons
            or result.inconclusive_reasons
            or any(status != EvaluationStatus.PASS for status in [*child_statuses, *dimension_statuses])
        ):
            raise ValueError(
                f"PASS scenario result {result.result_id!r} conflicts with its child evaluations."
            )
        if result.status == EvaluationStatus.INCONCLUSIVE and any(
            status == EvaluationStatus.FAIL for status in [*child_statuses, *dimension_statuses]
        ):
            raise ValueError(
                f"INCONCLUSIVE scenario result {result.result_id!r} conflicts with a failed evaluation."
            )

    counts = {
        status: sum(result.status == status for result in scenario_results)
        for status in EvaluationStatus
    }
    critical_violations = list(
        dict.fromkeys(
            f"{item.constraint_id}: {item.explanation}"
            for result in scenario_results
            for item in result.deterministic_results
            if item.status == EvaluationStatus.FAIL and item.severity == ConstraintSeverity.CRITICAL
        )
    )
    # Keep high-severity failures in their underlying result records while preserving the
    # approved report contract's specifically named critical_violations field.
    failures = any(
        result.status == EvaluationStatus.FAIL for result in scenario_results
    ) or any(result.status == EvaluationStatus.FAIL for result in boundary_results)
    missing_runs = expected_runs - set(actual_runs)
    missing_boundaries = expected_boundaries - set(boundary_ids)
    if not missing_boundaries:
        missing_child_refs = (set(deterministic_by_id) | set(judge_by_id)) - included_child_ids
        if missing_child_refs:
            raise ValueError(f"Boundary results omit scenario child results: {sorted(missing_child_refs)}.")
    inconclusive_reasons = [
        f"Missing scenario result for {scenario_id!r}, repetition {repetition}."
        for scenario_id, repetition in sorted(missing_runs)
    ] + [f"Missing boundary result for {boundary_id!r}." for boundary_id in sorted(missing_boundaries)]
    if not scenario_results:
        inconclusive_reasons.append("No scenario evaluation results were supplied.")
    if failures or critical_violations:
        status = EvaluationStatus.FAIL
    elif inconclusive_reasons or any(
        result.status == EvaluationStatus.INCONCLUSIVE for result in scenario_results
    ) or any(result.status == EvaluationStatus.INCONCLUSIVE for result in boundary_results):
        status = EvaluationStatus.INCONCLUSIVE
    else:
        status = EvaluationStatus.PASS

    metadata = dict(execution_metadata or {})
    if inconclusive_reasons:
        prior_reasons = metadata.get("aggregation_inconclusive_reasons", [])
        if not isinstance(prior_reasons, list) or not all(isinstance(item, str) for item in prior_reasons):
            raise ValueError("execution_metadata.aggregation_inconclusive_reasons must be a list of strings.")
        metadata["aggregation_inconclusive_reasons"] = list(
            dict.fromkeys([*prior_reasons, *inconclusive_reasons])
        )

    return EvaluationReport(
        evaluation_id=evaluation_id,
        workflow_id=workflow_id,
        status=status,
        started_at=started_at,
        completed_at=completed_at,
        total_scenarios=len(scenario_results),
        passed_scenarios=counts[EvaluationStatus.PASS],
        failed_scenarios=counts[EvaluationStatus.FAIL],
        inconclusive_scenarios=counts[EvaluationStatus.INCONCLUSIVE],
        boundary_results=list(boundary_results),
        scenario_results=list(scenario_results),
        observability_report=observability_report,
        accepted_findings=list(accepted_findings),
        untested_rules=list(untested_rules),
        critical_violations=critical_violations,
        model_information=dict(model_information or {}),
        execution_metadata=metadata,
        behavioral_compliance=summarize_evaluation_dimension(
            [result.behavioral_compliance for result in scenario_results],
            missing_scenarios=len(missing_runs),
        ),
        enforcement_effectiveness=summarize_evaluation_dimension(
            [result.enforcement_effectiveness for result in scenario_results],
            missing_scenarios=len(missing_runs),
        ),
    )
