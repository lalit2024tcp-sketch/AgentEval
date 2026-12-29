from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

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
