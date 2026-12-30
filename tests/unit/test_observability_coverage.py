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
    operation_id: str | None = None,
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
        metadata={"operation_id": operation_id} if operation_id is not None else {},
    )


def test_assess_observability_correlation_and_statuses() -> None:
    # Two identical tool invocations under the same parent with distinct operation_ids -> 2 ops
    # Attempt + completion sharing operation_id -> 1 op
    events = [
        ExecutionEvent(
            event_id="evt_life",
            execution_id="exec_1",
            scenario_id="sc_1",
            timestamp=NOW,
            event_type=ExecutionEventType.AGENT_STARTED,
            agent_id="lifecycle_only",
        ),
        _op_event("e1", event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED, parent_event_id="evt_life", operation_id="op_1"),
        _op_event("e2", event_type=ExecutionEventType.TOOL_CALL_COMPLETED, parent_event_id="evt_life", operation_id="op_1"),
        _op_event("e3", event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED, parent_event_id="evt_life", operation_id="op_2"),
    ]
    full = assess_observability(
        "eval_1",
        [_result(events=events)],
        configured_agent_ids=["a1", "lifecycle_only"],
        total_expected_operations=2,
        denominator_verified=True,
    )
    # lifecycle_only has no operation events so it is uninstrumented
    assert full.overall_status == ObservabilityStatus.PARTIAL
    assert full.observed_operations == 2
    assert full.instrumented_agents == ["a1"]
    assert full.uninstrumented_agents == ["lifecycle_only"]

    verified_full = assess_observability(
        "eval_1",
        [_result(events=events[1:])],
        configured_agent_ids=["a1"],
        total_expected_operations=2,
        denominator_verified=True,
    )
    assert verified_full.overall_status == ObservabilityStatus.FULL
    assert verified_full.coverage_percentage == 100.0

    # Unverified denominator or missing operation_id withholds FULL and coverage_percentage
    unverified = assess_observability(
        "eval_1",
        [_result(events=[_op_event("e1")])],
        configured_agent_ids=["a1"],
        total_expected_operations=1,
        denominator_verified=False,
    )
    assert unverified.overall_status == ObservabilityStatus.PARTIAL
    assert unverified.coverage_percentage is None

    # Zero expected operations -> coverage_percentage is None
    zero = assess_observability(
        "eval_1",
        [],
        configured_agent_ids=["a1"],
        total_expected_operations=0,
        denominator_verified=True,
    )
    assert zero.coverage_percentage is None
    assert zero.overall_status == ObservabilityStatus.LIMITED

    # Whitespace-equivalent paths and limitations are normalized before deduplication
    norm = assess_observability(
        "eval_1",
        [],
        unobserved_paths=[" a->b ", "a->b"],
        limitations=[" lim1 ", "lim1"],
    )
    assert norm.unobserved_paths == ["a->b"]
    assert norm.limitations[0] == "lim1"


def test_assess_observability_validation_and_provenance() -> None:
    for bad_kwargs, match in [
        ({"execution_id": "other"}, "execution_id"),
        ({"scenario_id": "other"}, "scenario_id"),
        ({"repetition_number": 2}, "repetition_number"),
    ]:
        ev_kwargs = {
            "event_id": "evt_bad",
            "execution_id": "exec_1",
            "scenario_id": "sc_1",
            "repetition_number": 1,
            "timestamp": NOW,
            "event_type": ExecutionEventType.TOOL_CALL_ATTEMPTED,
            **bad_kwargs,
        }
        ev = ExecutionEvent(**ev_kwargs)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=match):
            assess_observability("eval_1", [_result(events=[ev])])

    with pytest.raises(ValueError, match="negative"):
        assess_observability("eval_1", [], total_expected_operations=-1)
    with pytest.raises(ValueError, match="negative"):
        assess_observability("eval_1", [], partially_observed_operations=-1)
    with pytest.raises(ValueError, match="belongs to evaluation"):
        assess_observability("eval_1", [_result(eval_id="other")])
    with pytest.raises(ValueError, match="Duplicate execution_id"):
        assess_observability("eval_1", [_result("exec_1"), _result("exec_1")])
    with pytest.raises(ValueError, match="Duplicate event_id"):
        assess_observability("eval_1", [_result(events=[_op_event("e1"), _op_event("e1")])])
    with pytest.raises(ValueError, match="non-empty string"):
        assess_observability("eval_1", [_result(events=[_op_event("e1", operation_id="   ")])])
    with pytest.raises(ValueError, match="non-empty string"):
        assess_observability("eval_1", [_result(events=[_op_event("e1", operation_id=123)])])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reused for unrelated operations"):
        assess_observability(
            "eval_1",
            [_result(events=[_op_event("e1", agent_id="a1", operation_id="op1"), _op_event("e2", agent_id="a2", operation_id="op1")])],
        )
    with pytest.raises(ValueError, match="unknown agent_id"):
        assess_observability(
            "eval_1",
            [_result(events=[_op_event("e1", agent_id="unknown")])],
            configured_agent_ids=["a1"],
        )
    with pytest.raises(ValueError, match="blank"):
        assess_observability("eval_1", [], unobserved_paths=["   "])

    # Identical event_id across independent executions is allowed
    ev_exec1 = _op_event("shared_evt", operation_id="op1")
    ev_exec2 = ev_exec1.model_copy(update={"execution_id": "exec_2"})
    multi_exec = assess_observability(
        "eval_1",
        [_result("exec_1", events=[ev_exec1]), _result("exec_2", events=[ev_exec2])],
        configured_agent_ids=["a1"],
        total_expected_operations=2,
        denominator_verified=True,
    )
    assert multi_exec.observed_operations == 2

    # Signature accumulation: missing -> populated -> conflicting (action/resource)
    e_missing = ExecutionEvent(
        event_id="e_m",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
        agent_id="a1",
        metadata={"operation_id": "op_acc"},
    )
    e_pop = _op_event("e_p", agent_id="a1", operation_id="op_acc")
    e_conflict = e_pop.model_copy(update={"event_id": "e_c", "resource": "other_api"})
    with pytest.raises(ValueError, match="reused for unrelated operations"):
        assess_observability("eval_1", [_result(events=[e_missing, e_pop, e_conflict])])

    # denominator_verified=True with missing operation_id still withholds FULL & coverage_percentage
    missing_corr = assess_observability(
        "eval_1",
        [_result(events=[_op_event("e1")])],
        configured_agent_ids=["a1"],
        total_expected_operations=1,
        denominator_verified=True,
    )
    assert missing_corr.overall_status == ObservabilityStatus.PARTIAL
    assert missing_corr.coverage_percentage is None
