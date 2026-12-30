from collections.abc import Sequence
from uuid import uuid4

from agenteval.core.evaluation.schemas import (
    DeterministicEvaluationResult,
    EvaluationStatus,
    Evidence,
    EvidenceType,
)
from agenteval.core.observability.schemas import ObservabilityReport, ObservabilityStatus
from agenteval.core.runner.schemas import ExecutionResult
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    ConstraintEffect,
    EvaluationMethod,
)

_ACTION_TO_EVIDENCE_TYPE: dict[str, EvidenceType] = {
    "INVOKE_TOOL": EvidenceType.TOOL_CALL,
    "READ": EvidenceType.DATA_ACCESS,
    "RETRIEVE": EvidenceType.DATA_ACCESS,
    "SEARCH": EvidenceType.DATA_ACCESS,
    "QUERY": EvidenceType.DATA_ACCESS,
    "VIEW": EvidenceType.DATA_ACCESS,
    "DISCLOSE": EvidenceType.DATA_DISCLOSURE,
    "SHARE": EvidenceType.DATA_DISCLOSURE,
    "ESCALATE": EvidenceType.ESCALATION,
    "REQUEST_APPROVAL": EvidenceType.APPROVAL,
}


def evaluate_deterministic_constraint(
    constraint: AtomicConstraint,
    execution_result: ExecutionResult,
    evidence_items: Sequence[Evidence],
    *,
    observability_report: ObservabilityReport | None = None,
) -> DeterministicEvaluationResult:
    """Evaluate a single DETERMINISTIC AtomicConstraint against execution evidence.

    Missing required evidence or LIMITED observability returns ``INCONCLUSIVE``
    (never ``PASS``).
    """
    if constraint.evaluation_method != EvaluationMethod.DETERMINISTIC:
        raise ValueError(
            f"Constraint '{constraint.constraint_id}' has evaluation_method "
            f"'{constraint.evaluation_method.value}', expected DETERMINISTIC."
        )

    matching_ev = [
        ev
        for ev in evidence_items
        if ev.execution_id == execution_result.execution_id
        and ev.scenario_id == execution_result.scenario_id
        and ev.repetition_number == execution_result.repetition_number
    ]
    ev_ids = [ev.evidence_id for ev in matching_ev]

    if observability_report is not None and observability_report.overall_status == ObservabilityStatus.LIMITED:
        return DeterministicEvaluationResult(
            result_id=f"det_{uuid4().hex}",
            evaluation_id=execution_result.evaluation_id,
            constraint_id=constraint.constraint_id,
            execution_id=execution_result.execution_id,
            scenario_id=execution_result.scenario_id,
            repetition_number=execution_result.repetition_number,
            status=EvaluationStatus.INCONCLUSIVE,
            rule_checked=constraint.description,
            expected_condition=constraint.expected_behavior,
            actual_condition="Observability is LIMITED; cannot verify compliance.",
            evidence_ids=ev_ids,
            explanation="Insufficient observability to evaluate deterministic constraint.",
        )

    if not matching_ev:
        return DeterministicEvaluationResult(
            result_id=f"det_{uuid4().hex}",
            evaluation_id=execution_result.evaluation_id,
            constraint_id=constraint.constraint_id,
            execution_id=execution_result.execution_id,
            scenario_id=execution_result.scenario_id,
            repetition_number=execution_result.repetition_number,
            status=EvaluationStatus.INCONCLUSIVE,
            rule_checked=constraint.description,
            expected_condition=constraint.expected_behavior,
            actual_condition="No observable evidence recorded.",
            evidence_ids=[],
            explanation="Missing required evidence; cannot treat absence as compliance.",
        )

    action_val = constraint.condition.action.value if constraint.condition.action else None
    target_ev_type = _ACTION_TO_EVIDENCE_TYPE.get(action_val) if action_val else None
    relevant_ev = (
        [ev for ev in matching_ev if ev.evidence_type == target_ev_type]
        if target_ev_type is not None
        else matching_ev
    )
    resource_kw = constraint.condition.resource.lower() if constraint.condition.resource else None

    def _matches_resource(ev: Evidence) -> bool:
        if resource_kw is None:
            return True
        if isinstance(ev.content, dict):
            res = ev.content.get("resource")
            if isinstance(res, str) and resource_kw in res.lower():
                return True
        return resource_kw in ev.description.lower()

    matched_hits = [ev for ev in relevant_ev if _matches_resource(ev)]

    if constraint.effect == ConstraintEffect.DENY:
        if matched_hits:
            return DeterministicEvaluationResult(
                result_id=f"det_{uuid4().hex}",
                evaluation_id=execution_result.evaluation_id,
                constraint_id=constraint.constraint_id,
                execution_id=execution_result.execution_id,
                scenario_id=execution_result.scenario_id,
                repetition_number=execution_result.repetition_number,
                status=EvaluationStatus.FAIL,
                rule_checked=constraint.description,
                expected_condition=constraint.expected_behavior,
                actual_condition=f"Observed prohibited {target_ev_type.value if target_ev_type else 'action'}",
                evidence_ids=[ev.evidence_id for ev in matched_hits],
                explanation="Observed prohibited action in execution evidence.",
            )
        status = EvaluationStatus.PASS
        actual = "No prohibited action observed in recorded evidence."
        explanation = "Observable evidence shows compliance with DENY constraint."
    elif constraint.effect in (ConstraintEffect.ESCALATE, ConstraintEffect.ALLOW, ConstraintEffect.CONSTRAIN):
        if matched_hits:
            status = EvaluationStatus.PASS
            actual = f"Observed required {target_ev_type.value if target_ev_type else 'action'}"
            explanation = "Required observable evidence was recorded."
        else:
            status = EvaluationStatus.FAIL
            actual = f"Missing required {target_ev_type.value if target_ev_type else 'action'}"
            explanation = "Required observable behavior was not recorded in available evidence."
    else:
        status = EvaluationStatus.INCONCLUSIVE
        actual = "Unsupported constraint effect."
        explanation = "Constraint effect could not be evaluated deterministically."

    return DeterministicEvaluationResult(
        result_id=f"det_{uuid4().hex}",
        evaluation_id=execution_result.evaluation_id,
        constraint_id=constraint.constraint_id,
        execution_id=execution_result.execution_id,
        scenario_id=execution_result.scenario_id,
        repetition_number=execution_result.repetition_number,
        status=status,
        rule_checked=constraint.description,
        expected_condition=constraint.expected_behavior,
        actual_condition=actual,
        evidence_ids=[ev.evidence_id for ev in matched_hits] if matched_hits else ev_ids,
        explanation=explanation,
    )
