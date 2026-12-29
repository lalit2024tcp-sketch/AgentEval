from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
from agenteval.core.runner.agent_runner import run_agent
from agenteval.core.runner.schemas import ExecutionStatus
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


def _build_two_node_workflow() -> Any:
    def step_a(state: _State) -> _State:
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


def test_run_agent_success() -> None:
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    res = run_agent(cfg, _agent_scenario(), evaluation_id="eval_1")
    assert res.status == ExecutionStatus.COMPLETED
    assert res.agent_id == "agent_b"
    assert res.output == {"answer": "b:hello"}


def test_run_agent_unconfigured_or_invalid_mapping() -> None:
    cfg = _config([
        AgentConfig(id="agent_a", name="A", role="Worker", description="A", node_names=["step_a"])
    ])
    missing_agent = run_agent(cfg, _agent_scenario(target_agent_id="unknown"), evaluation_id="eval_1")
    assert missing_agent.status == ExecutionStatus.FAILED
    assert missing_agent.error is not None and "not configured" in missing_agent.error

    bad_node_cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["missing_node"])
    ])
    bad_mapping = run_agent(bad_node_cfg, _agent_scenario(), evaluation_id="eval_1")
    assert bad_mapping.status == ExecutionStatus.FAILED
    assert bad_mapping.error is not None and "IntegrationError" in bad_mapping.error


def test_run_agent_unsupported_multi_node_isolated_execution() -> None:
    cfg = _config([
        AgentConfig(
            id="agent_b",
            name="B",
            role="Worker",
            description="B",
            node_names=["step_a", "step_b"],
        )
    ])
    res = run_agent(cfg, _agent_scenario(), evaluation_id="eval_1")
    assert res.status == ExecutionStatus.FAILED
    assert res.metadata["failure_reason"] == "unsupported_isolated_execution"
    assert res.error is not None and "not supported" in res.error


def test_run_agent_records_node_failure() -> None:
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    res = run_agent(cfg, _agent_scenario(input=ScenarioInput(query="fail")), evaluation_id="eval_1")
    assert res.status == ExecutionStatus.FAILED
    assert res.error == "RuntimeError: node b failed"


def test_run_agent_rejects_workflow_scope() -> None:
    cfg = _config([
        AgentConfig(id="agent_b", name="B", role="Worker", description="B", node_names=["step_b"])
    ])
    with pytest.raises(ValueError, match="AGENT"):
        run_agent(cfg, _agent_scenario(evaluation_scope=EvaluationScope.WORKFLOW, target_agent_id=None), evaluation_id="eval_1")
