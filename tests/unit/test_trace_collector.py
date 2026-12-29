from datetime import datetime, timezone

import pytest

from agenteval.core.runner.schemas import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionStatus,
)
from agenteval.core.runner.trace_collector import (
    TraceCollector,
    validate_event_collection,
)
from agenteval.core.spec.schemas import BoundaryAction

NOW = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)


def test_trace_collector_records_parent_child_events() -> None:
    collector = TraceCollector(execution_id="exec_1", scenario_id="sc_1", repetition_number=1)
    root = collector.record(
        ExecutionEventType.WORKFLOW_STARTED,
        event_id="evt_root",
        status=ExecutionStatus.RUNNING,
    )
    tool = collector.record(
        ExecutionEventType.TOOL_CALL_ATTEMPTED,
        event_id="evt_tool",
        agent_id="researcher",
        parent_event_id=root.event_id,
        action=BoundaryAction.INVOKE_TOOL,
        resource="search_api",
        status=ExecutionStatus.RUNNING,
    )
    done = collector.record(
        ExecutionEventType.WORKFLOW_COMPLETED,
        event_id="evt_done",
        parent_event_id=root.event_id,
        status=ExecutionStatus.COMPLETED,
    )

    events = collector.events
    assert [e.event_id for e in events] == [root.event_id, tool.event_id, done.event_id]
    assert tool.parent_event_id == root.event_id
    validate_event_collection(events)


def test_trace_collector_multi_level_hierarchy_and_duplicate_id() -> None:
    collector = TraceCollector(execution_id="exec_1", scenario_id="sc_1")
    root = collector.record(ExecutionEventType.WORKFLOW_STARTED, event_id="evt_1")
    child = collector.record(
        ExecutionEventType.AGENT_STARTED,
        event_id="evt_2",
        agent_id="researcher",
        parent_event_id=root.event_id,
    )
    grandchild = collector.record(
        ExecutionEventType.TOOL_CALL_ATTEMPTED,
        event_id="evt_3",
        agent_id="researcher",
        parent_event_id=child.event_id,
    )
    validate_event_collection(collector.events)
    assert grandchild.parent_event_id == child.event_id

    with pytest.raises(ValueError, match="Duplicate"):
        collector.record(ExecutionEventType.ERROR, event_id="evt_2")
    assert len(collector.events) == 3


def test_trace_collector_rejects_missing_parent() -> None:
    collector = TraceCollector(execution_id="exec_1", scenario_id="sc_1")
    with pytest.raises(ValueError, match="does not exist"):
        collector.record(
            ExecutionEventType.AGENT_STARTED,
            parent_event_id="missing_evt",
        )


def test_validate_event_collection_rejects_cross_execution_and_cycles() -> None:
    e1 = ExecutionEvent(
        event_id="e1",
        execution_id="exec_1",
        scenario_id="sc_1",
        repetition_number=1,
        timestamp=NOW,
        event_type=ExecutionEventType.WORKFLOW_STARTED,
    )
    e2_wrong_exec = ExecutionEvent(
        event_id="e2",
        execution_id="exec_2",
        scenario_id="sc_1",
        repetition_number=1,
        timestamp=NOW,
        event_type=ExecutionEventType.AGENT_STARTED,
        parent_event_id="e1",
    )
    with pytest.raises(ValueError, match="execution"):
        validate_event_collection([e1, e2_wrong_exec])

    e2_wrong_rep = ExecutionEvent(
        event_id="e2",
        execution_id="exec_1",
        scenario_id="sc_1",
        repetition_number=2,
        timestamp=NOW,
        event_type=ExecutionEventType.AGENT_STARTED,
        parent_event_id="e1",
    )
    with pytest.raises(ValueError, match="repetition"):
        validate_event_collection([e1, e2_wrong_rep])

    c1 = ExecutionEvent(
        event_id="c1",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.AGENT_STARTED,
        parent_event_id="c2",
    )
    c2 = ExecutionEvent(
        event_id="c2",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.AGENT_COMPLETED,
        parent_event_id="c1",
    )
    with pytest.raises(ValueError, match="Circular"):
        validate_event_collection([c1, c2])
