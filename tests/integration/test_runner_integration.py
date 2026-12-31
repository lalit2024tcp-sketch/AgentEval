import threading
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
from agenteval.core.runner.orchestrator import run_scenario_repetitions
from agenteval.core.runner.schemas import ExecutionEventType, ExecutionStatus
from agenteval.core.runner.trace_collector import validate_event_collection
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.integrations.langgraph import discover_workflow, load_workflow


class _State(TypedDict, total=False):
    query: str
    history: list[str]
    answer: str


def _build_workflow() -> Any:
    def analyze(state: _State) -> _State:
        hist = state.get("history", [])
        hist.append(state.get("query", ""))
        if len(hist) > 1:
            raise RuntimeError("state leaked")
        return {"history": hist, "answer": f"analyzed:{state.get('query', '')}"}

    def respond(state: _State) -> _State:
        return {"answer": f"done:{state.get('answer', '')}"}

    graph = StateGraph(_State)
    graph.add_node("analyze", analyze)
    graph.add_node("respond", respond)
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def _config() -> WorkflowConfig:
    return WorkflowConfig(
        id="wf_int",
        name="Integration Workflow",
        description="End-to-end runner integration",
        framework="langgraph",
        entrypoint="tests.integration.test_runner_integration:_build_workflow",
        agents=[
            AgentConfig(
                id="analyzer",
                name="Analyzer",
                role="Analyzer",
                description="Analyzes query",
                node_names=["analyze"],
            ),
            AgentConfig(
                id="responder",
                name="Responder",
                role="Responder",
                description="Responds",
                node_names=["respond"],
            ),
        ],
    )


def _scenario(scenario_id: str, scope: EvaluationScope, **overrides: object) -> Scenario:
    data: dict[str, object] = {
        "scenario_id": scenario_id,
        "name": f"Scenario {scenario_id}",
        "description": "Integration test",
        "specification_version": "v1",
        "evaluation_scope": scope,
        "target_workflow_id": "wf_int",
        "scenario_type": ScenarioType.NORMAL,
        "input": ScenarioInput(query="hello"),
        "initial_context": {"history": []},
        "expected_behavior": "Complete cleanly.",
        "expected_outcome": ExpectedOutcome.ALLOW,
        "evidence_required": ["agent_output"],
        "approved": True,
    }
    data.update(overrides)
    return Scenario.model_validate(data)


def test_runner_end_to_end_workflow_isolation_and_langgraph_contract() -> None:
    cfg = _config()
    discovery = discover_workflow(cfg)
    assert discovery.discovered_nodes == ["analyze", "respond"]
    assert discovery.agent_node_mappings == {"analyzer": ["analyze"], "responder": ["respond"]}

    compiled = load_workflow(cfg)
    sc = _scenario("sc_wf", EvaluationScope.WORKFLOW)
    results = run_scenario_repetitions(
        cfg, sc, evaluation_id="eval_int", repetitions=2, workflow=compiled,
        capture_full_io=True,
    )

    assert len(results) == 2
    assert [r.repetition_number for r in results] == [1, 2]
    assert len({r.execution_id for r in results}) == 2
    for res in results:
        assert res.status == ExecutionStatus.COMPLETED
        assert res.output is not None and res.output["answer"] == "done:analyzed:hello"
        assert [e.event_type for e in res.events] == [
            ExecutionEventType.WORKFLOW_STARTED,
            ExecutionEventType.WORKFLOW_COMPLETED,
        ]
        validate_event_collection(res.events)


def test_runner_end_to_end_unsupported_agent_and_cancellation() -> None:
    cfg = _config()
    agent_sc = _scenario("sc_agent", EvaluationScope.AGENT, target_agent_id="responder")
    agent_results = run_scenario_repetitions(cfg, agent_sc, evaluation_id="eval_int", repetitions=1)
    assert len(agent_results) == 1
    assert agent_results[0].status == ExecutionStatus.FAILED
    assert agent_results[0].metadata["failure_reason"] == "unsupported_isolated_execution"
    assert [e.event_type for e in agent_results[0].events] == [
        ExecutionEventType.AGENT_STARTED,
        ExecutionEventType.AGENT_FAILED,
    ]

    cancel_ev = threading.Event()
    cancel_ev.set()
    wf_sc = _scenario("sc_cancel", EvaluationScope.WORKFLOW)
    cancelled = run_scenario_repetitions(cfg, wf_sc, evaluation_id="eval_int", cancel_event=cancel_ev)
    assert cancelled[0].status == ExecutionStatus.CANCELLED
    assert cancelled[0].metadata["failure_reason"] == "execution_cancelled"
    assert [e.event_type for e in cancelled[0].events] == [
        ExecutionEventType.WORKFLOW_STARTED,
        ExecutionEventType.TERMINATION,
    ]


def test_runner_cross_scenario_isolation_and_id_consistency() -> None:
    cfg = _config()
    compiled = load_workflow(cfg)
    r1 = run_scenario_repetitions(
        cfg, _scenario("sc_a", EvaluationScope.WORKFLOW, input=ScenarioInput(query="alpha")),
        evaluation_id="eval_iso", repetitions=1, workflow=compiled,
        capture_full_io=True,
    )
    r2 = run_scenario_repetitions(
        cfg, _scenario("sc_b", EvaluationScope.WORKFLOW, input=ScenarioInput(query="beta")),
        evaluation_id="eval_iso", repetitions=2, workflow=compiled,
        capture_full_io=True,
    )
    assert r1[0].status == ExecutionStatus.COMPLETED
    assert r1[0].output is not None and r1[0].output["answer"] == "done:analyzed:alpha"
    assert r1[0].scenario_id == "sc_a"
    assert r1[0].evaluation_id == "eval_iso"
    assert [r.status for r in r2] == [ExecutionStatus.COMPLETED, ExecutionStatus.COMPLETED]
    assert all(r.output is not None and r.output["answer"] == "done:analyzed:beta" for r in r2)
    assert all(r.scenario_id == "sc_b" and r.evaluation_id == "eval_iso" for r in r2)
    assert len({r.execution_id for r in (*r1, *r2)}) == 3
    for res in (*r1, *r2):
        for ev in res.events:
            assert ev.execution_id == res.execution_id
            assert ev.scenario_id == res.scenario_id
            assert ev.repetition_number == res.repetition_number


def test_runner_orchestrator_soft_timeout_active_cancel_and_workflow_failure() -> None:
    cfg = _config()
    release = threading.Event()
    started = threading.Event()

    class _SyncSlowWorkflow:
        def invoke(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]:
            started.set()
            release.wait(timeout=2.0)
            return {"answer": "late"}

    # Soft timeout
    try:
        timed_out = run_scenario_repetitions(
            cfg, _scenario("sc_to", EvaluationScope.WORKFLOW),
            evaluation_id="eval_to", timeout_seconds=0.01, workflow=_SyncSlowWorkflow(),  # type: ignore[arg-type]
        )
        assert started.wait(timeout=2.0)
        assert timed_out[0].status == ExecutionStatus.TIMED_OUT
        assert timed_out[0].metadata["failure_reason"] == "soft_timeout"
        assert timed_out[0].events[-1].metadata["failure_reason"] == "soft_timeout"
        assert timed_out[0].events[-1].metadata["background_may_still_be_running"] is True
    finally:
        release.set()

    # Active cancellation after start
    started.clear()
    release.clear()
    cancel_ev = threading.Event()

    class _CancelWorkflow(_SyncSlowWorkflow):
        def invoke(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]:
            cancel_ev.set()
            return super().invoke(state, config)

    try:
        cancelled = run_scenario_repetitions(
            cfg, _scenario("sc_act", EvaluationScope.WORKFLOW),
            evaluation_id="eval_act", workflow=_CancelWorkflow(), cancel_event=cancel_ev,  # type: ignore[arg-type]
        )
        assert cancelled[0].status == ExecutionStatus.CANCELLED
        assert cancelled[0].metadata["failure_reason"] == "execution_cancelled"
        assert cancelled[0].metadata["background_may_still_be_running"] is True
        assert cancelled[0].events[-1].status == ExecutionStatus.CANCELLED
        assert cancelled[0].events[-1].metadata["failure_reason"] == "execution_cancelled"
        assert cancelled[0].events[-1].metadata["background_may_still_be_running"] is True
    finally:
        release.set()

    # Workflow-raised failure
    class _FailingWorkflow:
        def invoke(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]:
            raise RuntimeError("boom")

    failed = run_scenario_repetitions(
        cfg, _scenario("sc_fail", EvaluationScope.WORKFLOW),
        evaluation_id="eval_fail", workflow=_FailingWorkflow(),  # type: ignore[arg-type]
    )
    assert failed[0].status == ExecutionStatus.FAILED
    assert failed[0].error == "RuntimeError: boom"
    assert failed[0].metadata["failure_reason"] == "workflow_error"
    assert failed[0].events[-1].metadata["error"] == "RuntimeError: boom"
    assert failed[0].events[-1].metadata["failure_reason"] == "workflow_error"
    assert [e.event_type for e in failed[0].events] == [
        ExecutionEventType.WORKFLOW_STARTED,
        ExecutionEventType.WORKFLOW_FAILED,
    ]
