import time
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from langchain_core.runnables import RunnableConfig

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
from agenteval.core.runner.schemas import ExecutionStatus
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
    result = run_workflow(cfg, _scenario(), evaluation_id="eval_1", repetition_number=1)

    assert result.status == ExecutionStatus.COMPLETED
    assert result.error is None
    assert result.output is not None
    assert result.output["answer"] == "echo:hello"
    assert result.completed_at is not None
    assert result.completed_at >= result.started_at
    assert result.metadata["allow_side_effects"] is False


def test_run_workflow_records_structured_failure() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_failing_workflow")
    result = run_workflow(cfg, _scenario(), evaluation_id="eval_1")

    assert result.status == ExecutionStatus.FAILED
    assert result.error is not None
    assert "RuntimeError: tool backend unavailable" in result.error
    assert result.completed_at is not None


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


def test_run_workflow_capacity_exhaustion_on_repeated_timeouts() -> None:
    class _SlowWorkflow:
        def invoke(self, state: dict[str, Any], config: RunnableConfig | None = None) -> dict[str, Any]:
            time.sleep(0.15)
            return {"answer": "late"}

    cfg = _workflow_config("tests.unit.test_workflow_runner:_build_ok_workflow")
    results = [
        run_workflow(
            cfg,
            _scenario(),
            evaluation_id="eval_1",
            repetition_number=i + 1,
            timeout_seconds=0.01,
            workflow=_SlowWorkflow(),  # type: ignore[arg-type]
        )
        for i in range(5)
    ]
    assert all(r.status == ExecutionStatus.TIMED_OUT for r in results[:4])
    assert results[4].status == ExecutionStatus.FAILED
    assert results[4].error is not None and "capacity exhausted" in results[4].error.lower()
    time.sleep(0.2)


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
    )
    assert result.status == ExecutionStatus.COMPLETED
    assert result.output == {"result": "non_dict_output"}
    assert result.metadata["allow_side_effects"] is True


def test_run_workflow_factory_failure() -> None:
    cfg = _workflow_config("tests.unit.test_workflow_runner:missing_factory")
    result = run_workflow(cfg, _scenario(), evaluation_id="eval_1")
    assert result.status == ExecutionStatus.FAILED
    assert result.error is not None and "IntegrationError" in result.error
    assert result.completed_at is not None
