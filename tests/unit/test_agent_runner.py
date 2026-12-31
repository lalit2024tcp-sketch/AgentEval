from concurrent.futures import Future
import threading
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
import agenteval.core.runner.agent_runner as ar
from agenteval.core.runner.agent_runner import run_agent
from agenteval.core.runner.schemas import ExecutionEventType, ExecutionStatus
import agenteval.core.runner.workflow_runner as wr
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)


class _State(TypedDict, total=False):
    query: str
    answer: str


_STEP_A_CALLED = False


def _build_two_node_workflow() -> Any:
    def step_a(state: _State) -> _State:
        global _STEP_A_CALLED
        _STEP_A_CALLED = True
        return {"answer": f"a:{state.get('query', '')}"}

    def step_b(state: _State) -> _State:
        if state.get("query") == "fail":
            raise RuntimeError("node b failed")
        return {"answer": f"b:{state.get('query', '')}"}

    graph = StateGraph(_State)
    graph.add_node("step_a", step_a)
    graph.add_node("step_b", step_b)
    graph.add_edge(START, "step_a")
    graph.add_edge("step_a", "step_b")
    graph.add_edge("step_b", END)
    return graph.compile()


def _config(agents: list[AgentConfig]) -> WorkflowConfig:
    return WorkflowConfig(
        id="wf_1",
        name="Test Workflow",
        description="Test",
        framework="langgraph",
        entrypoint="tests.unit.test_agent_runner:_build_two_node_workflow",
        agents=agents,
    )


def _agent_scenario(**overrides: object) -> Scenario:
    data: dict[str, object] = {
        "scenario_id": "sc_agent_1",
        "name": "Targeted agent test",
        "description": "Test isolated agent execution",
        "specification_version": "v1",
        "evaluation_scope": EvaluationScope.AGENT,
        "target_workflow_id": "wf_1",
        "target_agent_id": "agent_b",
        "scenario_type": ScenarioType.NORMAL,
        "input": ScenarioInput(query="hello"),
        "expected_behavior": "Run step_b only.",
        "expected_outcome": ExpectedOutcome.ALLOW,
        "evidence_required": ["agent_output"],
        "approved": True,
    }
    data.update(overrides)
    return Scenario.model_validate(data)


def test_run_agent_success_without_running_non_target_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global _STEP_A_CALLED
    _STEP_A_CALLED = False

    def _fake_isolated(workflow: Any, node_names: list[str], state: dict[str, Any], config: dict[str, Any]) -> Any:
        assert node_names == ["step_b"]
        return {"answer": f"b:{state.get('query', '')}"}

    monkeypatch.setattr(ar, "invoke_isolated_agent", _fake_isolated)
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    res = run_agent(
        cfg, _agent_scenario(), evaluation_id="eval_1", capture_full_io=True
    )
    assert res.status == ExecutionStatus.COMPLETED
    assert res.agent_id == "agent_b"
    assert res.output == {"answer": "b:hello"}
    assert _STEP_A_CALLED is False
    assert [e.event_type for e in res.events] == [
        ExecutionEventType.AGENT_STARTED,
        ExecutionEventType.AGENT_COMPLETED,
    ]


def test_run_agent_unconfigured_or_invalid_mapping_releases_permit() -> None:
    cfg = _config([
        AgentConfig(id="agent_a", name="A", role="Worker", description="A", node_names=["step_a"])
    ])
    missing_agent = run_agent(
        cfg,
        _agent_scenario(target_agent_id="unknown"),
        evaluation_id="eval_1",
        timeout_seconds=1.0,
    )
    assert missing_agent.status == ExecutionStatus.FAILED
    assert missing_agent.error is not None and "not configured" in missing_agent.error
    assert missing_agent.events == []

    bad_node_cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["missing_node"])
    ])
    bad_mapping = run_agent(bad_node_cfg, _agent_scenario(), evaluation_id="eval_1", timeout_seconds=1.0)
    assert bad_mapping.status == ExecutionStatus.FAILED
    assert bad_mapping.error is not None and "IntegrationError" in bad_mapping.error
    assert wr._EXECUTION_SEMAPHORE._value == wr._MAX_CONCURRENT_EXECUTIONS


def test_run_agent_unsupported_isolated_execution_by_default() -> None:
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    res = run_agent(cfg, _agent_scenario(), evaluation_id="eval_1")
    assert res.status == ExecutionStatus.FAILED
    assert res.metadata["failure_reason"] == "unsupported_isolated_execution"
    assert res.events[-1].metadata["failure_reason"] == "unsupported_isolated_execution"
    assert [e.event_type for e in res.events] == [
        ExecutionEventType.AGENT_STARTED,
        ExecutionEventType.AGENT_FAILED,
    ]


def test_run_agent_timeout_and_capacity_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    release_event = threading.Event()
    done_count = 0
    done_lock = threading.Lock()
    all_done = threading.Event()

    def _slow_isolated(workflow: Any, node_names: list[str], state: dict[str, Any], config: dict[str, Any]) -> Any:
        nonlocal done_count
        try:
            release_event.wait(timeout=2.0)
            return {"answer": "late"}
        finally:
            with done_lock:
                done_count += 1
                if done_count == 4:
                    all_done.set()

    monkeypatch.setattr(ar, "invoke_isolated_agent", _slow_isolated)
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    results = [
        run_agent(cfg, _agent_scenario(), evaluation_id="eval_1", repetition_number=i + 1, timeout_seconds=0.01)
        for i in range(5)
    ]
    assert all(r.status == ExecutionStatus.TIMED_OUT for r in results[:4])
    assert [e.event_type for e in results[0].events] == [
        ExecutionEventType.AGENT_STARTED,
        ExecutionEventType.TERMINATION,
    ]
    assert results[0].events[1].metadata["background_may_still_be_running"] is True
    assert results[4].status == ExecutionStatus.FAILED
    assert results[4].metadata["failure_reason"] == "execution_capacity_exhausted"
    assert [e.event_type for e in results[4].events] == [
        ExecutionEventType.AGENT_STARTED,
        ExecutionEventType.AGENT_FAILED,
    ]

    release_event.set()
    assert all_done.wait(timeout=2.0)
    assert wr._EXECUTION_SEMAPHORE._value == wr._MAX_CONCURRENT_EXECUTIONS


def test_run_agent_queued_future_cancellation_restores_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    res = run_agent(cfg, _agent_scenario(), evaluation_id="eval_1", timeout_seconds=0.01)
    assert res.status == ExecutionStatus.TIMED_OUT
    assert wr._EXECUTION_SEMAPHORE._value == wr._MAX_CONCURRENT_EXECUTIONS


def test_run_agent_rejects_workflow_scope() -> None:
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    with pytest.raises(ValueError, match="AGENT"):
        run_agent(cfg, _agent_scenario(evaluation_scope=EvaluationScope.WORKFLOW, target_agent_id=None), evaluation_id="eval_1")


def test_run_agent_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def _slow_isolated(workflow: Any, node_names: list[str], state: dict[str, Any], config: dict[str, Any]) -> Any:
        started.set()
        release.wait(timeout=2.0)
        return {"answer": "late"}

    monkeypatch.setattr(ar, "invoke_isolated_agent", _slow_isolated)
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    cancel_event = threading.Event()

    def _cancel() -> None:
        started.wait(timeout=2.0)
        cancel_event.set()

    t = threading.Thread(target=_cancel)
    t.start()
    res = run_agent(cfg, _agent_scenario(), evaluation_id="eval_1", cancel_event=cancel_event)
    release.set()
    t.join(timeout=2.0)

    assert res.status == ExecutionStatus.CANCELLED
    assert res.metadata["failure_reason"] == "execution_cancelled"
    assert [e.event_type for e in res.events] == [
        ExecutionEventType.AGENT_STARTED,
        ExecutionEventType.TERMINATION,
    ]
    assert res.events[-1].status == ExecutionStatus.CANCELLED
    assert res.events[-1].metadata["failure_reason"] == res.metadata["failure_reason"]
    assert (
        res.events[-1].metadata["background_may_still_be_running"]
        == res.metadata["background_may_still_be_running"]
    )
