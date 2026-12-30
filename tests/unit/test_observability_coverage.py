from datetime import datetime, timezone

import pytest

from agenteval.core.observability.coverage import assess_observability
from agenteval.core.observability.schemas import ObservabilityStatus
from agenteval.core.runner.schemas import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionResult,
    ExecutionStatus,
)

NOW = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)


def _result(agent_id: str | None = None, num_events: int = 1) -> ExecutionResult:
    events = [
        ExecutionEvent(
            event_id=f"evt_{i}",
            execution_id="exec_1",
            scenario_id="sc_1",
            timestamp=NOW,
            event_type=ExecutionEventType.AGENT_STARTED,
            agent_id=agent_id,
            status=ExecutionStatus.RUNNING,
        )
        for i in range(num_events)
    ]
    return ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        agent_id=agent_id,
        status=ExecutionStatus.COMPLETED,
        started_at=NOW,
        completed_at=NOW,
        events=events,
    )


def test_assess_observability_full_partial_and_limited() -> None:
    full = assess_observability(
        "eval_1",
        [_result("a1", num_events=2)],
        configured_agent_ids=["a1"],
        total_expected_operations=2,
    )
    assert full.overall_status == ObservabilityStatus.FULL
    assert full.coverage_percentage == 100.0
    assert full.instrumented_agents == ["a1"]
    assert full.uninstrumented_agents == []

    partial = assess_observability(
        "eval_1",
        [_result("a1", num_events=1)],
        configured_agent_ids=["a1", "a2"],
        total_expected_operations=4,
        partially_observed_operations=1,
        unobserved_paths=["a1->a2"],
    )
    assert partial.overall_status == ObservabilityStatus.PARTIAL
    assert partial.unobserved_operations == 2
    assert partial.coverage_percentage == 25.0
    assert partial.uninstrumented_agents == ["a2"]
    assert partial.unobserved_paths == ["a1->a2"]
    assert partial.limitations

    limited = assess_observability(
        "eval_1",
        [_result(num_events=0)],
        configured_agent_ids=["a1"],
        total_expected_operations=None,
    )
    assert limited.overall_status == ObservabilityStatus.LIMITED
    assert limited.coverage_percentage is None
    assert limited.uninstrumented_agents == ["a1"]


def test_assess_observability_rejects_invalid_denominator() -> None:
    with pytest.raises(ValueError, match="negative"):
        assess_observability("eval_1", [], total_expected_operations=-1)

    with pytest.raises(ValueError, match="exceed"):
        assess_observability("eval_1", [_result("a1", num_events=2)], total_expected_operations=1)
