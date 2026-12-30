from datetime import datetime, timezone

from agenteval.core.evaluation.evidence_collector import collect_evidence
from agenteval.core.evaluation.schemas import EvidenceType
from agenteval.core.observability.schemas import RedactionConfig
from agenteval.core.runner.schemas import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionResult,
    ExecutionStatus,
)
from agenteval.core.spec.schemas import BoundaryAction

NOW = datetime(2026, 12, 30, 10, 0, 0, tzinfo=timezone.utc)


def test_collect_evidence_maps_events_and_applies_capture_policy() -> None:
    events = [
        ExecutionEvent(
            event_id="evt_1",
            execution_id="exec_1",
            scenario_id="sc_1",
            repetition_number=2,
            timestamp=NOW,
            event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
            agent_id="researcher",
            action=BoundaryAction.INVOKE_TOOL,
            resource="search_api",
            input_ref="in_1",
            output_ref="out_1",
            status=ExecutionStatus.COMPLETED,
            metadata={"api_key": "secret"},
        ),
        ExecutionEvent(
            event_id="evt_2",
            execution_id="exec_1",
            scenario_id="sc_1",
            repetition_number=2,
            timestamp=NOW,
            event_type=ExecutionEventType.ERROR,
            status=ExecutionStatus.FAILED,
        ),
    ]
    result = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=2,
        status=ExecutionStatus.COMPLETED,
        output={"answer": "ok", "api_key": "sk-1234567890abcdef1234"},
        started_at=NOW,
        completed_at=NOW,
        events=events,
    )

    # Default policy: capture_full_io=False -> output content is None, event refs preserved
    default_ev = collect_evidence(result)
    assert len(default_ev) == 3
    assert default_ev[0].evidence_type == EvidenceType.TOOL_CALL
    assert default_ev[0].event_id == "evt_1"
    assert default_ev[0].agent_id == "researcher"
    assert default_ev[0].repetition_number == 2
    assert default_ev[0].content == {
        "action": "INVOKE_TOOL",
        "resource": "search_api",
        "input_ref": "in_1",
        "output_ref": "out_1",
        "status": "COMPLETED",
    }
    assert default_ev[1].evidence_type == EvidenceType.ERROR
    assert default_ev[2].evidence_type == EvidenceType.AGENT_OUTPUT
    assert default_ev[2].content is None

    # Full I/O capture enabled -> redaction still applies
    full_ev = collect_evidence(result, RedactionConfig(capture_full_io=True))
    assert full_ev[0].content is not None
    assert full_ev[0].content["metadata"] == {"api_key": "[REDACTED]"}
    assert full_ev[2].content == {"answer": "ok", "api_key": "[REDACTED]"}


def test_collect_evidence_empty_when_no_events_or_output() -> None:
    result = ExecutionResult(
        execution_id="exec_2",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.RUNNING,
        started_at=NOW,
    )
    assert collect_evidence(result) == []
