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
from agenteval.core.spec.schemas import BoundaryAction

NOW = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)


def _result(
    exec_id: str = "exec_1",
    eval_id: str = "eval_1",
    agent_id: str | None = None,
    events: list[ExecutionEvent] | None = None,
) -> ExecutionResult:
    return ExecutionResult(
        execution_id=exec_id,
        evaluation_id=eval_id,
        scenario_id="sc_1",
        agent_id=agent_id,
        status=ExecutionStatus.COMPLETED,
        started_at=NOW,
        completed_at=NOW,
        events=events or [],
    )


def _op_event(
    event_id: str,
    agent_id: str = "a1",
    event_type: ExecutionEventType = ExecutionEventType.TOOL_CALL_ATTEMPTED,
    parent_event_id: str | None = None,
) -> ExecutionEvent:
    return ExecutionEvent(
        event_id=event_id,
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=event_type,
        agent_id=agent_id,
        parent_event_id=parent_event_id,
        action=BoundaryAction.INVOKE_TOOL,
        resource="search_api",
    )


def test_assess_observability_full_partial_and_limited() -> None:
    # Lifecycle events are excluded; duplicate events for one logical operation count once
    events = [
        ExecutionEvent(
            event_id="evt_life",
            execution_id="exec_1",
            scenario_id="sc_1",
            timestamp=NOW,
            event_type=ExecutionEventType.AGENT_STARTED,
            agent_id="a1",
        ),
        _op_event("evt_op1", event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED, parent_event_id="evt_life"),
        _op_event("evt_op2", event_type=ExecutionEventType.TOOL_CALL_COMPLETED, parent_event_id="evt_life"),
    ]
    full = assess_observability(
        "eval_1",
        [_result(agent_id="a1", events=events)],
        configured_agent_ids=["a1"],
        total_expected_operations=1,
    )
    assert full.overall_status == ObservabilityStatus.FULL
    assert full.observed_operations == 1
    assert full.coverage_percentage == 100.0

    partial = assess_observability(
        "eval_1",
        [_result(agent_id="a1", events=[_op_event("evt_1")])],
        configured_agent_ids=["a1", "a2"],
        total_expected_operations=4,
        partially_observed_operations=1,
        unobserved_paths=["a1->a2"],
    )
    assert partial.overall_status == ObservabilityStatus.PARTIAL
    assert partial.unobserved_operations == 2
    assert partial.coverage_percentage == 25.0
    assert partial.uninstrumented_agents == ["a2"]

    # Missing configured_agent_ids cannot be FULL
    no_cfg = assess_observability(
        "eval_1",
        [_result(agent_id="a1", events=[_op_event("evt_1")])],
        total_expected_operations=1,
    )
    assert no_cfg.overall_status == ObservabilityStatus.PARTIAL

    limited = assess_observability(
        "eval_1",
        [_result(events=[])],
        configured_agent_ids=["a1"],
        total_expected_operations=None,
    )
    assert limited.overall_status == ObservabilityStatus.LIMITED
    assert limited.coverage_percentage is None


def test_assess_observability_validation_errors() -> None:
    with pytest.raises(ValueError, match="negative"):
        assess_observability("eval_1", [], total_expected_operations=-1)
    with pytest.raises(ValueError, match="negative"):
        assess_observability("eval_1", [], partially_observed_operations=-1)
    with pytest.raises(ValueError, match="belongs to evaluation"):
        assess_observability("eval_1", [_result(eval_id="other")])
    with pytest.raises(ValueError, match="Duplicate execution_id"):
        assess_observability("eval_1", [_result("exec_1"), _result("exec_1")])
    with pytest.raises(ValueError, match="blank"):
        assess_observability("eval_1", [], unobserved_paths=["   "])
    with pytest.raises(ValueError, match="blank"):
        assess_observability("eval_1", [], limitations=["  "])
