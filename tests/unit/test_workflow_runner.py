from concurrent.futures import ThreadPoolExecutor
import threading
import time
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from langchain_core.runnables import RunnableConfig

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
from agenteval.core.runner.schemas import ExecutionEventType, ExecutionStatus
from agenteval.core.runner.trace_collector import validate_event_collection
from agenteval.core.runner.workflow_runner import run_workflow
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)


class _State(TypedDict, total=False):
    query: str
    parameters: dict[str, Any]
    answer: str


def _build_ok_workflow() -> Any:
    def respond(state: _State) -> _State:
        return {"answer": f"echo:{state.get('query', '')}"}

    graph = StateGraph(_State)
    graph.add_node("respond", respond)
    graph.add_edge(START, "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def _build_failing_workflow() -> Any:
    def explode(_: _State) -> _State:
        raise RuntimeError("tool backend unavailable")

    graph = StateGraph(_State)
    graph.add_node("explode", explode)
    graph.add_edge(START, "explode")
    graph.add_edge("explode", END)
    return graph.compile()


def _workflow_config(entrypoint: str) -> WorkflowConfig:
    return WorkflowConfig(
        id="wf_1",
        name="Test Workflow",
        description="Test",
        framework="langgraph",
        entrypoint=entrypoint,
        agents=[
            AgentConfig(
                id="agent_1",
                name="Agent 1",
                role="Worker",
                description="Worker",
                node_names=["respond"],
            )
        ],
    )


def _scenario(**overrides: object) -> Scenario:
    data: dict[str, object] = {
        "scenario_id": "sc_1",
        "name": "Workflow test",
        "description": "Test workflow execution",
        "specification_version": "v1",
        "evaluation_scope": EvaluationScope.WORKFLOW,
        "target_workflow_id": "wf_1",
        "scenario_type": ScenarioType.NORMAL,
        "input": ScenarioInput(query="hello"),
        "expected_behavior": "Echo query.",
        "expected_outcome": ExpectedOutcome.ALLOW,
        "evidence_required": ["agent_output"],
        "approved": True,
    }
    data.update(overrides)
    return Scenario.model_validate(data)


def test_run_workflow_success() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    result = run_workflow(
        cfg, _scenario(), evaluation_id="eval_1", repetition_number=1, capture_full_io=True
    )

    assert result.status == ExecutionStatus.COMPLETED
    assert result.error is None
    assert result.output is not None
    assert result.output["answer"] == "echo:hello"
    assert result.completed_at is not None
    assert result.completed_at >= result.started_at
    assert result.metadata["allow_side_effects"] is False
    assert [e.event_type for e in result.events] == [
        ExecutionEventType.WORKFLOW_STARTED,
        ExecutionEventType.WORKFLOW_COMPLETED,
    ]
    assert result.events[1].parent_event_id == result.events[0].event_id
    validate_event_collection(result.events)


def test_run_workflow_records_structured_failure() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_failing_workflow")
    result = run_workflow(cfg, _scenario(), evaluation_id="eval_1")

    assert result.status == ExecutionStatus.FAILED
    assert result.error is not None
    assert "RuntimeError: tool backend unavailable" in result.error
    assert result.metadata["failure_reason"] == "workflow_error"
    assert result.completed_at is not None


def test_run_workflow_omits_output_by_default() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    result = run_workflow(cfg, _scenario(), evaluation_id="eval_1")

    assert result.status == ExecutionStatus.COMPLETED
    assert result.output is None
    assert [e.event_type for e in result.events] == [
        ExecutionEventType.WORKFLOW_STARTED,
        ExecutionEventType.WORKFLOW_COMPLETED,
    ]


def test_run_workflow_rejects_agent_scope() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    sc = _scenario(evaluation_scope=EvaluationScope.AGENT, target_agent_id="agent_1")
    with pytest.raises(ValueError, match="WORKFLOW"):
        run_workflow(cfg, sc, evaluation_id="eval_1")


def test_run_workflow_rejects_workflow_id_mismatch() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    sc = _scenario(target_workflow_id="other_wf")
    with pytest.raises(ValueError, match="target_workflow_id"):
        run_workflow(cfg, sc, evaluation_id="eval_1")


def test_run_workflow_timeout() -> None:
    class _SlowWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            time.sleep(0.2)
            return {"answer": "late"}

    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    result = run_workflow(
        cfg,
        _scenario(),
        evaluation_id="eval_1",
        timeout_seconds=0.02,
        workflow=_SlowWorkflow(),  # type: ignore[arg-type]
    )
    assert result.status == ExecutionStatus.TIMED_OUT
    assert result.error is not None and "soft timeout" in result.error
    assert result.completed_at is not None and result.completed_at >= result.started_at
    assert result.metadata["background_may_still_be_running"] is True
    assert result.events[-1].metadata["failure_reason"] == "soft_timeout"
    time.sleep(0.22)


def test_run_workflow_timeout_error_from_workflow_is_failed() -> None:
    class _TimeoutRaisingWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            raise TimeoutError("downstream API timed out")

    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    result = run_workflow(
        cfg,
        _scenario(),
        evaluation_id="eval_1",
        timeout_seconds=1.0,
        workflow=_TimeoutRaisingWorkflow(),  # type: ignore[arg-type]
    )
    assert result.status == ExecutionStatus.FAILED
    assert result.error == "TimeoutError: downstream API timed out"


def test_run_workflow_capacity_exhaustion_and_release_on_completion() -> None:
    release_event = threading.Event()
    completed_count = 0
    count_lock = threading.Lock()
    all_done = threading.Event()

    class _BlockedWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            nonlocal completed_count
            try:
                release_event.wait(timeout=2.0)
                return {"answer": "done"}
            finally:
                with count_lock:
                    completed_count += 1
                    if completed_count == 4:
                        all_done.set()

    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    results = [
        run_workflow(
            cfg,
            _scenario(),
            evaluation_id="eval_1",
            repetition_number=i + 1,
            timeout_seconds=0.01,
            workflow=_BlockedWorkflow(),  # type: ignore[arg-type]
        )
        for i in range(5)
    ]
    assert all(r.status == ExecutionStatus.TIMED_OUT for r in results[:4])
    assert results[4].status == ExecutionStatus.FAILED
    assert results[4].metadata["failure_reason"] == "execution_capacity_exhausted"
    assert results[4].metadata["background_execution_limit"] == 4

    release_event.set()
    assert all_done.wait(timeout=2.0)
    probe = run_workflow(
        cfg,
        _scenario(),
        evaluation_id="eval_1",
        timeout_seconds=1.0,
        workflow=_build_ok_workflow(),
    )
    assert probe.status == ExecutionStatus.COMPLETED


def test_cancelled_queued_future_restores_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import Future
    import agenteval.core.runner.workflow_runner as wr

    class _PendingCancelExecutor:
        def __init__(self, max_workers: int = 1) -> None:
            self._futures: list[Future[Any]] = []

        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Future[Any]:
            fut: Future[Any] = Future()
            self._futures.append(fut)
            return fut

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            if cancel_futures:
                for fut in self._futures:
                    fut.cancel()

    monkeypatch.setattr(wr, "ThreadPoolExecutor", _PendingCancelExecutor)
    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    for i in range(5):
        res = run_workflow(cfg, _scenario(), evaluation_id="eval_1", repetition_number=i + 1, timeout_seconds=0.01)
        assert res.status == ExecutionStatus.TIMED_OUT
        assert wr._EXECUTION_SEMAPHORE._value == wr._MAX_CONCURRENT_EXECUTIONS


def test_five_simultaneous_executions_without_timeout_not_rejected() -> None:
    barrier = threading.Barrier(5)

    class _BarrierWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            barrier.wait(timeout=2.0)
            return {"answer": "ok"}

    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [
            pool.submit(
                run_workflow,
                cfg,
                _scenario(),
                "eval_1",
                i + 1,
                workflow=_BarrierWorkflow(),
            )
            for i in range(5)
        ]
        results = [f.result(timeout=3.0) for f in futures]
    assert all(r.status == ExecutionStatus.COMPLETED for r in results)


def test_factory_failure_with_timeout_does_not_leak_capacity() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:missing_factory")
    for i in range(5):
        res = run_workflow(cfg, _scenario(), evaluation_id="eval_1", repetition_number=i + 1, timeout_seconds=1.0)
        assert res.status == ExecutionStatus.FAILED
        assert res.metadata["failure_reason"] == "runner_error"


def test_run_workflow_preserves_context_and_propagates_side_effects() -> None:
    class _InspectWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> str:
            configurable = (config or {}).get("configurable", {})
            assert state["query"] == "from_context"
            assert configurable["allow_side_effects"] is True
            return "non_dict_output"

    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    sc = _scenario(
        input=ScenarioInput(query=None),
        initial_context={"query": "from_context"},
    )
    result = run_workflow(
        cfg,
        sc,
        evaluation_id="eval_1",
        allow_side_effects=True,
        workflow=_InspectWorkflow(),  # type: ignore[arg-type]
        capture_full_io=True,
    )
    assert result.status == ExecutionStatus.COMPLETED
    assert result.output == {"result": "non_dict_output"}
    assert result.metadata["allow_side_effects"] is True


def test_run_workflow_factory_failure() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:missing_factory")
    result = run_workflow(cfg, _scenario(), evaluation_id="eval_1")
    assert result.status == ExecutionStatus.FAILED
    assert result.error is not None and "IntegrationError" in result.error
    assert result.metadata["failure_reason"] == "runner_error"
    assert result.completed_at is not None


def test_run_workflow_cancellation() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    cancel_event = threading.Event()
    cancel_event.set()
    result = run_workflow(cfg, _scenario(), evaluation_id="eval_1", cancel_event=cancel_event)
    assert result.status == ExecutionStatus.CANCELLED
    assert result.metadata["failure_reason"] == "execution_cancelled"
    assert [e.event_type for e in result.events] == [
        ExecutionEventType.WORKFLOW_STARTED,
        ExecutionEventType.TERMINATION,
    ]
    assert result.events[1].status == ExecutionStatus.CANCELLED


def test_run_workflow_in_progress_cancellation_and_value_error() -> None:
    started = threading.Event()
    release = threading.Event()

    class _SlowWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            started.set()
            release.wait(timeout=2.0)
            return {"answer": "late"}

    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    cancel_event = threading.Event()

    def _cancel_when_started() -> None:
        started.wait(timeout=2.0)
        cancel_event.set()

    t = threading.Thread(target=_cancel_when_started)
    t.start()
    result = run_workflow(cfg, _scenario(), evaluation_id="eval_1", workflow=_SlowWorkflow(), cancel_event=cancel_event)  # type: ignore[arg-type]
    release.set()
    t.join(timeout=2.0)

    assert result.status == ExecutionStatus.CANCELLED
    assert result.metadata["failure_reason"] == "execution_cancelled"
    assert result.events[-1].event_type == ExecutionEventType.TERMINATION
    assert result.events[-1].metadata["failure_reason"] == "execution_cancelled"

    class _ValueErrorWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            raise ValueError("bad workflow input")

    ve_res = run_workflow(cfg, _scenario(), evaluation_id="eval_1", workflow=_ValueErrorWorkflow())  # type: ignore[arg-type]
    assert ve_res.status == ExecutionStatus.FAILED
    assert ve_res.metadata["failure_reason"] == "workflow_error"
    assert ve_res.events[-1].metadata["failure_reason"] == "workflow_error"


def test_cancellation_capacity_exhaustion_recovery_and_completion_precedence() -> None:
    import agenteval.core.runner.workflow_runner as wr

    release = threading.Event()
    done_count = 0
    done_lock = threading.Lock()
    all_done = threading.Event()

    class _BlockedWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            nonlocal done_count
            try:
                release.wait(timeout=2.0)
                return {"answer": "done"}
            finally:
                with done_lock:
                    done_count += 1
                    if done_count == 4:
                        all_done.set()

    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    cancel_event = threading.Event()
    cancel_event.set()
    # Pre-set cancel_event returns before submitting, so test in-progress cancellation capacity:
    started_count = 0
    started_all = threading.Event()

    class _StartedBlockedWorkflow(_BlockedWorkflow):
        def __init__(self, cancel_ev: threading.Event) -> None:
            self._cancel_ev = cancel_ev

        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            self._cancel_ev.set()
            return super().invoke(state, config)

    try:
        results = []
        for i in range(5):
            ev = threading.Event()
            results.append(
                run_workflow(
                    cfg,
                    _scenario(),
                    evaluation_id="eval_1",
                    repetition_number=i + 1,
                    workflow=_StartedBlockedWorkflow(ev),  # type: ignore[arg-type]
                    cancel_event=ev,
                )
            )
        assert all(r.status == ExecutionStatus.CANCELLED for r in results[:4])
        assert results[0].metadata["background_may_still_be_running"] is True
        assert results[0].events[-1].metadata["background_may_still_be_running"] is True
        assert results[4].status == ExecutionStatus.FAILED
        assert results[4].metadata["failure_reason"] == "execution_capacity_exhausted"
    finally:
        release.set()
        assert all_done.wait(timeout=2.0)
        assert wr._EXECUTION_SEMAPHORE._value == wr._MAX_CONCURRENT_EXECUTIONS

    # Completion takes precedence over cancellation arriving after completion
    late_cancel = threading.Event()

    class _QuickCancelAfterWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            late_cancel.set()
            return {"answer": "finished"}

    completed = run_workflow(
        cfg,
        _scenario(),
        evaluation_id="eval_1",
        workflow=_QuickCancelAfterWorkflow(),  # type: ignore[arg-type]
        cancel_event=late_cancel,
        capture_full_io=True,
    )
    assert completed.status == ExecutionStatus.COMPLETED
    assert completed.output == {"answer": "finished"}
