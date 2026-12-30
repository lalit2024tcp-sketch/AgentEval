from collections.abc import Collection, Sequence
from datetime import datetime, timezone
from uuid import uuid4

from agenteval.core.observability.schemas import (
    ObservabilityReport,
    ObservabilityStatus,
)
from agenteval.core.runner.schemas import ExecutionResult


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

    Missing observations are never treated as proof that an operation did not occur.
    ``coverage_percentage`` is computed only when ``total_expected_operations > 0``.
    """
    observed_agents = {
        ev.agent_id
        for res in results
        for ev in res.events
        if ev.agent_id is not None
    } | {res.agent_id for res in results if res.agent_id is not None}

    configured = set(configured_agent_ids)
    instrumented = sorted(observed_agents)
    uninstrumented = sorted(configured - observed_agents)

    observed_ops = sum(len(res.events) for res in results)
    if total_expected_operations is not None:
        if total_expected_operations < 0:
            raise ValueError("total_expected_operations cannot be negative.")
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

    unique_paths = list(dict.fromkeys(unobserved_paths))
    unique_limitations = list(dict.fromkeys(limitations))
    if not unique_limitations and (uninstrumented or unique_paths or total_expected_operations is None):
        unique_limitations.append(
            "Missing observations do not prove absence of uninstrumented behavior."
        )

    if (
        total_expected_operations is not None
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
