from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from agenteval.core.runner.schemas import (
    EvaluationConfig,
    ExecutionContext,
    ExecutionEvent,
    ExecutionEventType,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
)
from agenteval.core.scenarios.schemas import EvaluationScope
from agenteval.core.spec.schemas import BoundaryAction

NOW = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)


def _context() -> ExecutionContext:
    return ExecutionContext(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=1,
        session_id="sess_1",
        initial_state={"k": "v"},
        started_at=NOW,
    )


def test_execution_enums() -> None:
    assert [s.value for s in ExecutionStatus] == [
        "RUNNING",
        "COMPLETED",
        "FAILED",
        "TIMED_OUT",
        "CANCELLED",
    ]
    assert ExecutionEventType.WORKFLOW_STARTED.value == "WORKFLOW_STARTED"
    assert ExecutionEventType.TOOL_CALL_BLOCKED.value == "TOOL_CALL_BLOCKED"
    assert ExecutionEventType.AGENT_HANDOFF.value == "AGENT_HANDOFF"
    assert len(ExecutionEventType) == 17


def test_evaluation_config_and_context_validation() -> None:
    cfg = EvaluationConfig(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        scenario_ids=["sc_1"],
        repetitions=2,
        timeout_seconds=30.0,
    )
    assert cfg.execution_scope == EvaluationScope.WORKFLOW
    assert cfg.isolation_enabled is True
    assert cfg.repetitions == 2
    assert EvaluationConfig.model_validate_json(cfg.model_dump_json()) == cfg

    ctx = _context()
    assert ExecutionContext.model_validate_json(ctx.model_dump_json()) == ctx

    with pytest.raises(ValidationError):
        EvaluationConfig(evaluation_id="eval_1", workflow_id="wf_1", scenario_ids=[])

    with pytest.raises(ValidationError):
        EvaluationConfig(
            evaluation_id="eval_1",
            workflow_id="wf_1",
            scenario_ids=["sc_1"],
            timeout_seconds=-1.0,
        )

    with pytest.raises(ValidationError):
        EvaluationConfig(
            evaluation_id="eval_1",
            workflow_id="wf_1",
            scenario_ids=["sc_1"],
            unknown_field="x",
        )

    with pytest.raises(ValidationError):
        ExecutionContext(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            repetition_number=0,
            session_id="sess_1",
            started_at=NOW,
        )

    with pytest.raises(ValidationError):
        ExecutionContext(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            session_id="sess_1",
            started_at=datetime(2026, 12, 29, 10, 0, 0),
        )


def test_execution_request_scope_and_roundtrip() -> None:
    ctx = _context()
    req = ExecutionRequest(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=1,
        execution_scope=EvaluationScope.AGENT,
        target_agent_id="researcher",
        input={"query": "hello"},
        context=ctx,
    )
    assert ExecutionRequest.model_validate_json(req.model_dump_json()) == req

    with pytest.raises(ValidationError):
        ExecutionRequest(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            execution_scope=EvaluationScope.AGENT,
            context=ctx,
        )

    with pytest.raises(ValidationError):
        ExecutionRequest(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            execution_scope=EvaluationScope.WORKFLOW,
            target_agent_id="researcher",
            context=ctx,
        )

    with pytest.raises(ValidationError):
        ExecutionRequest(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            execution_scope=EvaluationScope.AGENT,
            target_agent_id="   ",
            context=ctx,
        )

    with pytest.raises(ValidationError):
        ExecutionRequest(
            execution_id="exec_other",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            execution_scope=EvaluationScope.WORKFLOW,
            context=ctx,
        )


def test_execution_result_timestamps_and_roundtrip() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    res = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=2,
        status=ExecutionStatus.COMPLETED,
        input_ref="in_1",
        output_ref="out_1",
        output={"text": "ok"},
        started_at=NOW.astimezone(ist),
        completed_at=(NOW + timedelta(seconds=5)).astimezone(ist),
    )
    assert res.started_at.tzinfo == timezone.utc
    assert res.completed_at is not None and res.completed_at.tzinfo == timezone.utc
    assert ExecutionResult.model_validate_json(res.model_dump_json()) == res

    running = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.RUNNING,
        started_at=NOW,
    )
    assert running.completed_at is None

    with pytest.raises(ValidationError):
        ExecutionResult(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            status=ExecutionStatus.RUNNING,
            started_at=NOW,
            completed_at=NOW,
        )

    with pytest.raises(ValidationError):
        ExecutionResult(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            status=ExecutionStatus.COMPLETED,
            started_at=NOW,
        )

    with pytest.raises(ValidationError):
        ExecutionResult(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            status=ExecutionStatus.FAILED,
            started_at=NOW,
            completed_at=NOW + timedelta(seconds=1),
        )

    with pytest.raises(ValidationError):
        ExecutionResult(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            status=ExecutionStatus.FAILED,
            error="boom",
            started_at=NOW,
            completed_at=NOW - timedelta(seconds=1),
        )


def test_execution_event_parent_child_and_roundtrip() -> None:
    parent = ExecutionEvent(
        event_id="evt_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.WORKFLOW_STARTED,
        status=ExecutionStatus.RUNNING,
    )
    child = ExecutionEvent(
        event_id="evt_2",
        execution_id="exec_1",
        scenario_id="sc_1",
        repetition_number=1,
        timestamp=NOW + timedelta(seconds=1),
        event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
        agent_id="researcher",
        parent_event_id=parent.event_id,
        action=BoundaryAction.INVOKE_TOOL,
        resource="search_api",
        input_ref="in_evt_2",
        output_ref="out_evt_2",
        status=ExecutionStatus.COMPLETED,
    )
    assert ExecutionEvent.model_validate_json(child.model_dump_json()) == child

    with pytest.raises(ValidationError):
        ExecutionEvent(
            event_id="evt_self",
            execution_id="exec_1",
            scenario_id="sc_1",
            timestamp=NOW,
            event_type=ExecutionEventType.ERROR,
            parent_event_id="evt_self",
        )

    with pytest.raises(ValidationError):
        ExecutionEvent(
            event_id="evt_naive",
            execution_id="exec_1",
            scenario_id="sc_1",
            timestamp=datetime(2026, 12, 29, 10, 0, 0),
            event_type=ExecutionEventType.ERROR,
        )
