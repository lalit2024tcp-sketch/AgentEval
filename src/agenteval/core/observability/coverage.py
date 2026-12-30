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
    denominator_verified: bool = False,
    partially_observed_operations: int = 0,
    unobserved_paths: Collection[str] = (),
    limitations: Collection[str] = (),
) -> ObservabilityReport:
    """Assess observability coverage and explicit instrumentation limitations.

    - Validates every event's ``execution_id``, ``scenario_id``, and ``repetition_number``
      against its containing ``ExecutionResult``.
    - Deduplicates correlated operation events only via explicit ``metadata["operation_id"]``
      (non-empty ``str``); events without ``operation_id`` are counted individually and
      withhold ``FULL`` status.
    - ``instrumented_agents`` includes only agents with operation-level events.
    - ``denominator_verified`` is a caller assertion (not independently verified provenance);
      ``coverage_percentage`` and ``FULL`` status require ``denominator_verified=True``,
      ``not missing_correlation``, and ``total_expected_operations > 0``.
    """
    if partially_observed_operations < 0:
        raise ValueError("partially_observed_operations cannot be negative.")
    if total_expected_operations is not None and total_expected_operations < 0:
        raise ValueError("total_expected_operations cannot be negative.")

    configured = set(configured_agent_ids)
    seen_exec_ids: set[str] = set()
    seen_event_ids: set[tuple[str, str]] = set()
    op_instrumented_agents: set[str] = set()
    observed_ops_keys: set[tuple[str, str]] = set()
    op_signatures: dict[tuple[str, str], tuple[str | None, str | None, str | None]] = {}
    missing_correlation = False

    for res in results:
        if res.evaluation_id != evaluation_id:
            raise ValueError(
                f"Execution '{res.execution_id}' belongs to evaluation '{res.evaluation_id}', "
                f"expected '{evaluation_id}'."
            )
        if res.execution_id in seen_exec_ids:
            raise ValueError(f"Duplicate execution_id '{res.execution_id}' in results.")
        seen_exec_ids.add(res.execution_id)

        for ev in res.events:
            ev_key = (res.execution_id, ev.event_id)
            if ev_key in seen_event_ids:
                raise ValueError(f"Duplicate event_id '{ev.event_id}' in execution '{res.execution_id}'.")
            seen_event_ids.add(ev_key)
            if ev.execution_id != res.execution_id:
                raise ValueError(
                    f"Event '{ev.event_id}' execution_id '{ev.execution_id}' "
                    f"does not match result '{res.execution_id}'."
                )
            if ev.scenario_id != res.scenario_id:
                raise ValueError(
                    f"Event '{ev.event_id}' scenario_id '{ev.scenario_id}' "
                    f"does not match result '{res.scenario_id}'."
                )
            if ev.repetition_number != res.repetition_number:
                raise ValueError(
                    f"Event '{ev.event_id}' repetition_number {ev.repetition_number} "
                    f"does not match result {res.repetition_number}."
                )

            if ev.event_type in _OPERATION_EVENT_TYPES:
                if ev.agent_id is not None:
                    if configured and ev.agent_id not in configured:
                        raise ValueError(
                            f"Event '{ev.event_id}' references unknown agent_id '{ev.agent_id}'."
                        )
                    op_instrumented_agents.add(ev.agent_id)
                if "operation_id" in ev.metadata:
                    raw_op_id = ev.metadata["operation_id"]
                    if not isinstance(raw_op_id, str) or not raw_op_id.strip():
                        raise ValueError(
                            f"Event '{ev.event_id}' operation_id must be a non-empty string."
                        )
                    op_id = raw_op_id.strip()
                    key = (res.execution_id, op_id)
                    sig = (
                        ev.agent_id,
                        ev.action.value if ev.action is not None else None,
                        ev.resource,
                    )
                    if key in op_signatures:
                        prev = op_signatures[key]
                        if any(
                            a is not None and b is not None and a != b
                            for a, b in zip(prev, sig)
                        ):
                            raise ValueError(
                                f"operation_id '{op_id}' reused for unrelated operations."
                            )
                        op_signatures[key] = (
                            prev[0] if prev[0] is not None else sig[0],
                            prev[1] if prev[1] is not None else sig[1],
                            prev[2] if prev[2] is not None else sig[2],
                        )
                    else:
                        op_signatures[key] = sig
                    observed_ops_keys.add(key)
                else:
                    missing_correlation = True
                    observed_ops_keys.add((res.execution_id, ev.event_id))

    instrumented = sorted(op_instrumented_agents)
    uninstrumented = sorted(configured - op_instrumented_agents)

    observed_ops = len(observed_ops_keys)
    if total_expected_operations is not None:
        if observed_ops + partially_observed_operations > total_expected_operations:
            raise ValueError(
                "observed_operations + partially_observed_operations cannot exceed total_expected_operations."
            )
        unobserved_ops = total_expected_operations - observed_ops - partially_observed_operations
        coverage = (
            round((observed_ops / total_expected_operations) * 100.0, 2)
            if denominator_verified and not missing_correlation and total_expected_operations > 0
            else None
        )
    else:
        unobserved_ops = 0
        coverage = None

    norm_paths = [p.strip() for p in unobserved_paths]
    if any(not p for p in norm_paths):
        raise ValueError("unobserved_paths cannot contain blank entries.")
    unique_paths = list(dict.fromkeys(norm_paths))

    norm_limitations = [lim.strip() for lim in limitations]
    if any(not lim for lim in norm_limitations):
        raise ValueError("limitations cannot contain blank entries.")
    unique_limitations = list(dict.fromkeys(norm_limitations))

    def _add_lim(msg: str) -> None:
        if msg not in unique_limitations:
            unique_limitations.append(msg)

    if not configured:
        _add_lim("Configured agent list not provided; instrumentation completeness cannot be verified.")
    if uninstrumented:
        _add_lim(f"Uninstrumented agents: {', '.join(uninstrumented)}; missing observations do not prove absence.")
    if unique_paths:
        _add_lim(f"Unobserved execution paths: {', '.join(unique_paths)}.")
    if total_expected_operations is None:
        _add_lim("Total expected operations unknown; coverage percentage unavailable.")
    elif not denominator_verified:
        _add_lim("Expected-operation denominator is unverified; coverage percentage withheld.")
    if missing_correlation:
        _add_lim("Operation correlation ID missing on one or more events; deduplication is unverified.")

    if (
        total_expected_operations is not None
        and denominator_verified
        and not missing_correlation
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
