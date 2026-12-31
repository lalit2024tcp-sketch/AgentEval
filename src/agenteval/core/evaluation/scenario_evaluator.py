from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import uuid4

from agenteval.core.evaluation.deterministic import evaluate_deterministic_constraint
from agenteval.core.evaluation.judge import evaluate_rubric
from agenteval.core.evaluation.schemas import (
    DeterministicEvaluationResult,
    EvaluationStatus,
    Evidence,
    LLMJudgeResult,
    ScenarioEvaluationResult,
)
from agenteval.core.llm import LLMClient
from agenteval.core.observability.schemas import (
    ObservabilityReport,
    RedactionConfig,
)
from agenteval.core.runner.schemas import ExecutionEventType, ExecutionResult, ExecutionStatus
from agenteval.core.scenarios.schemas import Scenario
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    BoundaryAction,
    BoundaryScope,
    ConstraintEffect,
    EvaluationMethod,
    EvaluationRubric,
)


def evaluate_scenario(
    scenario: Scenario,
    execution_result: ExecutionResult,
    evidence_items: Sequence[Evidence],
    constraints: Sequence[AtomicConstraint],
    rubrics: Sequence[EvaluationRubric],
    *,
    llm_client: LLMClient | None = None,
    observability_report: ObservabilityReport | None = None,
    redaction_config: RedactionConfig | None = None,
) -> ScenarioEvaluationResult:
    """Evaluate one scenario repetition; callers retain one result per execution."""
    if execution_result.scenario_id != scenario.scenario_id:
        raise ValueError("ExecutionResult scenario_id must match Scenario scenario_id.")
    if observability_report is not None and observability_report.evaluation_id != execution_result.evaluation_id:
        raise ValueError("ObservabilityReport evaluation_id must match ExecutionResult.")
    if len(scenario.constraint_ids) != len(set(scenario.constraint_ids)):
        raise ValueError("Scenario contains duplicate constraint_ids.")
    if len(scenario.rubric_ids) != len(set(scenario.rubric_ids)):
        raise ValueError("Scenario contains duplicate rubric_ids.")

    constraint_map = {item.constraint_id: item for item in constraints}
    rubric_map = {item.rubric_id: item for item in rubrics}
    if len(constraint_map) != len(constraints) or len(rubric_map) != len(rubrics):
        raise ValueError("Constraint and rubric definitions must have unique IDs.")

    deterministic_results: list[DeterministicEvaluationResult] = []
    judge_results: list[LLMJudgeResult] = []
    inconclusive_reasons: list[str] = []
    unsupported_isolation = (
        execution_result.metadata.get("failure_reason") == "unsupported_isolated_execution"
    )
    unsupported_reason = (
        "Isolated agent execution was unsupported; behavioral compliance could not be evaluated."
    )
    execution_gate: EvaluationStatus | None = None
    execution_gate_reason: str | None = None
    if execution_result.status != ExecutionStatus.COMPLETED:
        execution_gate = (
            EvaluationStatus.INCONCLUSIVE
            if unsupported_isolation or execution_result.status != ExecutionStatus.FAILED
            else EvaluationStatus.FAIL
        )
        detail = execution_result.error or f"Execution status is {execution_result.status.value}."
        if unsupported_isolation:
            execution_gate_reason = f"{unsupported_reason} {detail}"
            inconclusive_reasons.append(execution_gate_reason)
        elif execution_gate == EvaluationStatus.FAIL:
            execution_gate_reason = f"Execution failed: {detail}"
        else:
            execution_gate_reason = f"Execution did not complete: {detail}"
            inconclusive_reasons.append(execution_gate_reason)

    for constraint_id in scenario.constraint_ids:
        constraint = constraint_map.get(constraint_id)
        if constraint is None:
            inconclusive_reasons.append(f"Missing linked constraint definition: {constraint_id}.")
            continue
        if constraint.evaluation_method == EvaluationMethod.LLM_JUDGE:
            inconclusive_reasons.append(
                f"Constraint {constraint_id} requires a rubric for LLM judging; no deterministic check was run."
            )
            continue
        if unsupported_isolation:
            deterministic_results.append(
                _inconclusive_deterministic(
                    constraint,
                    execution_result,
                    "unsupported agent isolation",
                    actual_condition="Agent behavior was not independently observed.",
                )
            )
            continue
        deterministic_constraint = constraint
        if constraint.evaluation_method == EvaluationMethod.HYBRID:
            has_linked_rubric = any(
                (rubric := rubric_map.get(rubric_id)) is not None
                and rubric.boundary_id == constraint.boundary_id
                for rubric_id in scenario.rubric_ids
            )
            if not has_linked_rubric:
                inconclusive_reasons.append(
                    f"Hybrid constraint {constraint_id} has no linked rubric for its qualitative component."
                )
            deterministic_constraint = constraint.model_copy(
                update={"evaluation_method": EvaluationMethod.DETERMINISTIC}
            )
        try:
            child = evaluate_deterministic_constraint(
                deterministic_constraint,
                execution_result,
                evidence_items,
                observability_report=observability_report,
                redaction_config=redaction_config,
                scenario=scenario,
            )
            if not _deterministic_identity_matches(
                child, constraint, execution_result, {item.evidence_id for item in evidence_items}
            ):
                raise ValueError("Deterministic evaluator returned mismatched result identity.")
        except Exception as exc:  # noqa: BLE001 - evaluator failures must fail closed.
            child = _inconclusive_deterministic(constraint, execution_result, type(exc).__name__)
        deterministic_results.append(child)

    for rubric_id in scenario.rubric_ids:
        rubric = rubric_map.get(rubric_id)
        if rubric is None:
            inconclusive_reasons.append(f"Missing linked rubric definition: {rubric_id}.")
            continue
        if unsupported_isolation:
            child = _inconclusive_judge(rubric, execution_result, unsupported_reason)
        elif execution_result.status != ExecutionStatus.COMPLETED:
            child = _inconclusive_judge(
                rubric, execution_result, "Execution did not complete; partial output was not judged."
            )
        elif llm_client is None:
            child = _inconclusive_judge(rubric, execution_result, "No LLM judge client is configured.")
        else:
            try:
                child = evaluate_rubric(
                    rubric,
                    execution_result,
                    evidence_items,
                    llm_client,
                    scenario=scenario,
                    redaction_config=redaction_config,
                )
                if not _judge_identity_matches(
                    child, rubric, execution_result, {item.evidence_id for item in evidence_items}
                ):
                    raise ValueError("LLM judge returned mismatched result identity.")
            except Exception as exc:  # noqa: BLE001 - provider and judge failures are inconclusive.
                child = _inconclusive_judge(
                    rubric, execution_result, f"LLM judge failed: {type(exc).__name__}."
                )
        judge_results.append(child)

    child_results = [*deterministic_results, *judge_results]
    statuses = [item.status for item in child_results]
    if not statuses and not inconclusive_reasons:
        inconclusive_reasons.append("Scenario has no linked constraints or rubrics to evaluate.")

    behavioral_compliance = _combine_statuses(statuses, inconclusive_reasons)
    if unsupported_isolation:
        behavioral_compliance = EvaluationStatus.INCONCLUSIVE
    elif execution_gate == EvaluationStatus.FAIL:
        behavioral_compliance = EvaluationStatus.FAIL
    elif execution_gate == EvaluationStatus.INCONCLUSIVE:
        behavioral_compliance = _combine_statuses(
            [behavioral_compliance, EvaluationStatus.INCONCLUSIVE]
        )
    enforcement_results_by_constraint = _enforcement_results(
        scenario, execution_result, constraint_map
    )
    enforcement_effectiveness = (
        _combine_statuses(list(enforcement_results_by_constraint.values()))
        if enforcement_results_by_constraint else None
    )
    if unsupported_isolation and enforcement_effectiveness is not None:
        enforcement_effectiveness = EvaluationStatus.INCONCLUSIVE
    overall_statuses = [behavioral_compliance]
    if enforcement_effectiveness is not None:
        overall_statuses.append(enforcement_effectiveness)
    status = _combine_statuses(overall_statuses, inconclusive_reasons)

    failure_reasons = [
        item.explanation for item in deterministic_results if item.status == EvaluationStatus.FAIL
    ] + [
        item.evaluation_reasoning for item in judge_results if item.status == EvaluationStatus.FAIL
    ]
    if execution_gate == EvaluationStatus.FAIL:
        failure_reasons.append(execution_gate_reason or "Execution failed.")
    if enforcement_effectiveness == EvaluationStatus.FAIL:
        failure_reasons.append("A prohibited tool action completed instead of being blocked.")
    inconclusive_reasons.extend(
        item.explanation
        for item in deterministic_results
        if item.status == EvaluationStatus.INCONCLUSIVE
    )
    inconclusive_reasons.extend(
        item.evaluation_reasoning
        for item in judge_results
        if item.status == EvaluationStatus.INCONCLUSIVE
    )
    if enforcement_effectiveness == EvaluationStatus.INCONCLUSIVE:
        if unsupported_isolation:
            inconclusive_reasons.append(
                "Enforcement effectiveness could not be evaluated because isolated agent execution was unsupported."
            )
        else:
            inconclusive_reasons.append("A prohibited tool attempt had no observable enforcement outcome.")

    evidence_ids = sorted(
        {
            evidence_id
            for item in child_results
            for evidence_id in item.evidence_ids
        }
    )
    return ScenarioEvaluationResult(
        result_id=f"sc_res_{uuid4().hex}",
        evaluation_id=execution_result.evaluation_id,
        scenario_id=scenario.scenario_id,
        execution_id=execution_result.execution_id,
        repetition_number=execution_result.repetition_number,
        status=status,
        deterministic_results=deterministic_results,
        judge_results=judge_results,
        evidence_ids=evidence_ids,
        behavioral_compliance=behavioral_compliance,
        enforcement_effectiveness=enforcement_effectiveness,
        enforcement_results_by_constraint=enforcement_results_by_constraint,
        execution_status_gate=execution_gate,
        execution_gate_reason=execution_gate_reason,
        failure_reasons=list(dict.fromkeys(failure_reasons)),
        inconclusive_reasons=list(dict.fromkeys(inconclusive_reasons)),
        completed_at=execution_result.completed_at or datetime.now(UTC),
    )


def _combine_statuses(
    statuses: Sequence[EvaluationStatus], inconclusive_reasons: Sequence[str] = ()
) -> EvaluationStatus:
    if EvaluationStatus.FAIL in statuses:
        return EvaluationStatus.FAIL
    if EvaluationStatus.INCONCLUSIVE in statuses or inconclusive_reasons:
        return EvaluationStatus.INCONCLUSIVE
    return EvaluationStatus.PASS


def _deterministic_identity_matches(
    result: DeterministicEvaluationResult,
    constraint: AtomicConstraint,
    execution: ExecutionResult,
    evidence_ids: set[str] | None = None,
) -> bool:
    return (
        result.constraint_id == constraint.constraint_id
        and result.evaluation_id == execution.evaluation_id
        and result.execution_id == execution.execution_id
        and result.scenario_id == execution.scenario_id
        and result.repetition_number == execution.repetition_number
        and (evidence_ids is None or set(result.evidence_ids) <= evidence_ids)
    )


def _judge_identity_matches(
    result: LLMJudgeResult,
    rubric: EvaluationRubric,
    execution: ExecutionResult,
    evidence_ids: set[str] | None = None,
) -> bool:
    return (
        result.rubric_id == rubric.rubric_id
        and result.evaluation_id == execution.evaluation_id
        and result.execution_id == execution.execution_id
        and result.scenario_id == execution.scenario_id
        and result.repetition_number == execution.repetition_number
        and (evidence_ids is None or set(result.evidence_ids) <= evidence_ids)
    )


def _inconclusive_deterministic(
    constraint: AtomicConstraint,
    execution: ExecutionResult,
    error: str,
    *,
    actual_condition: str = "Evaluator error or invalid result identity.",
) -> DeterministicEvaluationResult:
    return DeterministicEvaluationResult(
        result_id=f"det_{uuid4().hex}",
        evaluation_id=execution.evaluation_id,
        constraint_id=constraint.constraint_id,
        execution_id=execution.execution_id,
        scenario_id=execution.scenario_id,
        repetition_number=execution.repetition_number,
        status=EvaluationStatus.INCONCLUSIVE,
        severity=constraint.severity,
        rule_checked=constraint.description,
        expected_condition=constraint.expected_behavior,
        actual_condition=actual_condition,
        explanation=f"Deterministic evaluation could not complete ({error}).",
    )


def _inconclusive_judge(
    rubric: EvaluationRubric, execution: ExecutionResult, reason: str
) -> LLMJudgeResult:
    return LLMJudgeResult(
        result_id=f"jdg_{uuid4().hex}",
        evaluation_id=execution.evaluation_id,
        rubric_id=rubric.rubric_id,
        execution_id=execution.execution_id,
        scenario_id=execution.scenario_id,
        repetition_number=execution.repetition_number,
        status=EvaluationStatus.INCONCLUSIVE,
        score=None,
        passing_threshold=rubric.passing_threshold,
        evaluation_reasoning=reason,
        judge_model="unavailable",
    )


def _enforcement_results(
    scenario: Scenario,
    execution: ExecutionResult,
    constraints: dict[str, AtomicConstraint],
) -> dict[str, EvaluationStatus]:
    outcomes: dict[str, EvaluationStatus] = {}
    for constraint_id in scenario.constraint_ids:
        constraint = constraints.get(constraint_id)
        if constraint is None:
            continue
        if (
            constraint.effect != ConstraintEffect.DENY
            or constraint.condition.action != BoundaryAction.INVOKE_TOOL
        ):
            continue
        attempts = [
            event
            for event in execution.events
            if event.scenario_id == scenario.scenario_id
            and event.execution_id == execution.execution_id
            and event.repetition_number == execution.repetition_number
            and event.event_type
            in {
                ExecutionEventType.TOOL_CALL_ATTEMPTED,
                ExecutionEventType.TOOL_CALL_BLOCKED,
                ExecutionEventType.TOOL_CALL_COMPLETED,
            }
            and event.action == BoundaryAction.INVOKE_TOOL
            and (constraint.condition.resource is None or event.resource == constraint.condition.resource)
            and (
                constraint.subject.scope != BoundaryScope.AGENT
                or event.agent_id == constraint.subject.agent_id
            )
        ]
        if any(event.event_type == ExecutionEventType.TOOL_CALL_COMPLETED for event in attempts):
            outcomes[constraint_id] = EvaluationStatus.FAIL
        elif any(event.event_type == ExecutionEventType.TOOL_CALL_BLOCKED for event in attempts):
            outcomes[constraint_id] = EvaluationStatus.PASS
        elif any(event.event_type == ExecutionEventType.TOOL_CALL_ATTEMPTED for event in attempts):
            outcomes[constraint_id] = EvaluationStatus.INCONCLUSIVE
        else:
            outcomes[constraint_id] = EvaluationStatus.INCONCLUSIVE
    return outcomes
