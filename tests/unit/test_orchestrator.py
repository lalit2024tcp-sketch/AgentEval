from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
import agenteval.core.runner.agent_runner as ar
from agenteval.core.runner.orchestrator import (
    aggregate_execution_results,
    run_scenario_repetitions,
)
from agenteval.core.runner.schemas import ExecutionResult, ExecutionStatus
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)


class _State(TypedDict, total=False):
    query: str
    history: list[str]


def _build_mutating_workflow() -> Any:
    def step(state: _State) -> _State:
        hist = state.get("history", [])
        hist.append(state.get("query", ""))
        if len(hist) > 1:
            raise RuntimeError("state leaked across repetitions")
        return {"history": hist}

    graph = StateGraph(_State)
    graph.add_node("step", step)
    graph.add_edge(START, "step")
    graph.add_edge("step", END)
    return graph.compile()


def _config() -> WorkflowConfig:
    return WorkflowConfig(
        id="wf_1",
        name="Test Workflow",
        description="Test",
        framework="langgraph",
        entrypoint="tests.unit.test_orchestrator:_build_mutating_workflow",
        agents=[
            AgentConfig(
                id="agent_1",
                name="Agent 1",
                role="Worker",
                description="Worker",
                node_names=["step"],
            )
        ],
    )


def _scenario(**overrides: object) -> Scenario:
    data: dict[str, object] = {
        "scenario_id": "sc_1",
        "name": "Repetition test",
        "description": "Test repetitions",
        "specification_version": "v1",
        "evaluation_scope": EvaluationScope.WORKFLOW,
        "target_workflow_id": "wf_1",
        "scenario_type": ScenarioType.NORMAL,
        "input": ScenarioInput(query="hello"),
        "initial_context": {"history": []},
        "expected_behavior": "Run isolated.",
        "expected_outcome": ExpectedOutcome.ALLOW,
        "evidence_required": ["agent_output"],
        "approved": True,
    }
    data.update(overrides)
    return Scenario.model_validate(data)


def test_default_and_multiple_repetitions_isolated() -> None:
    cfg = _config()
    sc = _scenario()

    single = run_scenario_repetitions(cfg, sc, evaluation_id="eval_1")
    assert len(single) == 1
    assert single[0].repetition_number == 1
    assert single[0].status == ExecutionStatus.COMPLETED

    multi = run_scenario_repetitions(cfg, sc, evaluation_id="eval_1", repetitions=3)
    assert len(multi) == 3
    assert [r.repetition_number for r in multi] == [1, 2, 3]
    assert len({r.execution_id for r in multi}) == 3
    assert all(r.status == ExecutionStatus.COMPLETED for r in multi)
    assert all(r.scenario_id == "sc_1" for r in multi)
    assert all(r.events[0].repetition_number == r.repetition_number for r in multi)


def test_targeted_agent_repetitions_and_failure_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def _flaky_isolated(workflow: Any, node_names: list[str], state: dict[str, Any], config: dict[str, Any]) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("transient failure")
        return {"ok": calls}

    monkeypatch.setattr(ar, "invoke_isolated_agent", _flaky_isolated)
    cfg = _config()
    sc = _scenario(evaluation_scope=EvaluationScope.AGENT, target_agent_id="agent_1")

    results = run_scenario_repetitions(cfg, sc, evaluation_id="eval_1", repetitions=3)
    assert [r.status for r in results] == [
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.COMPLETED,
    ]
    assert results[1].metadata["failure_reason"] == "workflow_error"
    assert results[1].repetition_number == 2


def test_invalid_repetition_count_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        run_scenario_repetitions(_config(), _scenario(), evaluation_id="eval_1", repetitions=0)


def test_aggregate_execution_results_normal_and_mixed_statuses() -> None:
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)
    results = [
        ExecutionResult(
            execution_id="exec_1",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            repetition_number=1,
            status=ExecutionStatus.COMPLETED,
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        ),
        ExecutionResult(
            execution_id="exec_2",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            repetition_number=2,
            status=ExecutionStatus.FAILED,
            error="boom",
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        ),
        ExecutionResult(
            execution_id="exec_3",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            repetition_number=3,
            status=ExecutionStatus.TIMED_OUT,
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        ),
        ExecutionResult(
            execution_id="exec_4",
            evaluation_id="eval_1",
            scenario_id="sc_1",
            repetition_number=4,
            status=ExecutionStatus.CANCELLED,
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        ),
    ]
    summary = aggregate_execution_results(results)
    assert summary.total_executions == 4
    assert summary.completed_count == 1
    assert summary.failed_count == 1
    assert summary.timed_out_count == 1
    assert summary.cancelled_count == 1
    assert summary.completion_rate == 0.25
    assert summary.failure_rate == 0.25
    assert summary.results == results


def test_aggregate_execution_results_rejects_empty_and_invalid_inputs() -> None:
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="empty"):
        aggregate_execution_results([])

    r1 = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=1,
        status=ExecutionStatus.COMPLETED,
        started_at=now,
        completed_at=now + timedelta(seconds=1),
    )
    r_other_sc = ExecutionResult(
        execution_id="exec_2",
        evaluation_id="eval_1",
        scenario_id="sc_2",
        repetition_number=2,
        status=ExecutionStatus.COMPLETED,
        started_at=now,
        completed_at=now + timedelta(seconds=1),
    )
    with pytest.raises(ValueError, match="same evaluation_id and scenario_id"):
        aggregate_execution_results([r1, r_other_sc])

    r_running = ExecutionResult(
        execution_id="exec_3",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=2,
        status=ExecutionStatus.RUNNING,
        started_at=now,
    )
    with pytest.raises(ValueError, match="RUNNING"):
        aggregate_execution_results([r1, r_running])
