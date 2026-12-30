from collections.abc import Collection, Sequence
from datetime import datetime, timezone
from uuid import uuid4

from agenteval.core.observability.schemas import (
    ObservabilityReport,
    ObservabilityStatus,
)
from agenteval.core.runner.schemas import ExecutionEventType, ExecutionResult

_OPERATION_EVENT_TYPES: frozenset[ExecutionEventType] = frozenset(
    {
        ExecutionEventType.TOOL_CALL_ATTEMPTED,
        ExecutionEventType.TOOL_CALL_BLOCKED,
        ExecutionEventType.TOOL_CALL_COMPLETED,
        ExecutionEventType.DATA_ACCESS,
        ExecutionEventType.DATA_DISCLOSURE,
        ExecutionEventType.AGENT_HANDOFF,
        ExecutionEventType.ESCALATION,
        ExecutionEventType.APPROVAL_REQUESTED,
    }
)


def assess_observability(
    evaluation_id: str,
    results: Sequence[ExecutionResult],
    *,
    configured_agent_ids: Collection[str] = (),
    total_expected_operations: int | None = None,
    partially_observed_operations: int = 0,
    unobserved_paths: Collection[str] = (),
    limitations: Collection[str] = (),
) -> ObservabilityReport:
    """Assess observability coverage and explicit instrumentation limitations.

    Only non-lifecycle operation events (tool calls, data access/disclosure,
    handoffs, escalations, approvals) count toward ``observed_operations``,
    deduplicated by logical operation key. Missing observations never prove
    absence of uninstrumented behavior.
    """
    if partially_observed_operations < 0:
        raise ValueError("partially_observed_operations cannot be negative.")
    if total_expected_operations is not None and total_expected_operations < 0:
        raise ValueError("total_expected_operations cannot be negative.")

    seen_exec_ids: set[str] = set()
    observed_agents: set[str] = set()
    observed_ops_keys: set[tuple[str, str, str | None, str | None]] = set()

    for res in results:
        if res.evaluation_id != evaluation_id:
            raise ValueError(
                f"Execution '{res.execution_id}' belongs to evaluation '{res.evaluation_id}', "
                f"expected '{evaluation_id}'."
            )
        if res.execution_id in seen_exec_ids:
            raise ValueError(f"Duplicate execution_id '{res.execution_id}' in results.")
        seen_exec_ids.add(res.execution_id)

        if res.agent_id is not None:
            observed_agents.add(res.agent_id)
        for ev in res.events:
            if ev.agent_id is not None:
                observed_agents.add(ev.agent_id)
            if ev.event_type in _OPERATION_EVENT_TYPES:
                op_key = (
                    res.execution_id,
                    ev.parent_event_id or ev.event_id,
                    ev.action.value if ev.action is not None else None,
                    ev.resource,
                )
                observed_ops_keys.add(op_key)

    configured = set(configured_agent_ids)
    instrumented = sorted(observed_agents)
    uninstrumented = sorted(configured - observed_agents)

    observed_ops = len(observed_ops_keys)
    if total_expected_operations is not None:
        if observed_ops + partially_observed_operations > total_expected_operations:
            raise ValueError(
                "observed_operations + partially_observed_operations cannot exceed total_expected_operations."
            )
        unobserved_ops = total_expected_operations - observed_ops - partially_observed_operations
        coverage = (
            round((observed_ops / total_expected_operations) * 100.0, 2)
            if total_expected_operations > 0
            else None
        )
    else:
        unobserved_ops = 0
        coverage = None

    unique_paths = [p.strip() for p in dict.fromkeys(unobserved_paths)]
    if any(not p for p in unique_paths):
        raise ValueError("unobserved_paths cannot contain blank entries.")
    unique_limitations = [lim.strip() for lim in dict.fromkeys(limitations)]
    if any(not lim for lim in unique_limitations):
        raise ValueError("limitations cannot contain blank entries.")

    if not configured:
        lim = "Configured agent list not provided; instrumentation completeness cannot be verified."
        if lim not in unique_limitations:
            unique_limitations.append(lim)
    if uninstrumented:
        lim = f"Uninstrumented agents: {', '.join(uninstrumented)}; missing observations do not prove absence."
        if lim not in unique_limitations:
            unique_limitations.append(lim)
    if unique_paths:
        lim = f"Unobserved execution paths: {', '.join(unique_paths)}."
        if lim not in unique_limitations:
            unique_limitations.append(lim)
    if total_expected_operations is None:
        lim = "Total expected operations unknown; coverage percentage unavailable."
        if lim not in unique_limitations:
            unique_limitations.append(lim)

    if (
        total_expected_operations is not None
        and bool(configured)
        and unobserved_ops == 0
        and partially_observed_operations == 0
        and not uninstrumented
        and not unique_paths
    ):
        status = ObservabilityStatus.FULL
    elif observed_ops > 0 or partially_observed_operations > 0:
        status = ObservabilityStatus.PARTIAL
    else:
        status = ObservabilityStatus.LIMITED

    return ObservabilityReport(
        report_id=f"obs_{uuid4().hex}",
        evaluation_id=evaluation_id,
        overall_status=status,
        total_expected_operations=total_expected_operations,
        observed_operations=observed_ops,
        partially_observed_operations=partially_observed_operations,
        unobserved_operations=unobserved_ops,
        instrumented_agents=instrumented,
        uninstrumented_agents=uninstrumented,
        unobserved_paths=unique_paths,
        limitations=unique_limitations,
        coverage_percentage=coverage,
        generated_at=datetime.now(timezone.utc),
    )
