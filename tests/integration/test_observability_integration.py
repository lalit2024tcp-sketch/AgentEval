from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
from agenteval.core.evaluation.evidence_collector import (
    associate_evidence_with_scenario,
    collect_evidence,
    validate_evidence_collection,
)
from agenteval.core.evaluation.schemas import EvidenceType
from agenteval.core.observability.coverage import assess_observability
from agenteval.core.observability.schemas import ObservabilityStatus, RedactionConfig
from agenteval.core.runner.orchestrator import run_scenario_repetitions
from agenteval.core.runner.schemas import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionResult,
    ExecutionStatus,
)
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.integrations.langgraph import load_workflow


class _State(TypedDict, total=False):
    query: str
    answer: str
    api_key: str


def _build_workflow() -> Any:
    def respond(state: _State) -> _State:
        return {"answer": f"ok:{state.get('query', '')}", "api_key": "sk-1234567890abcdef1234"}

    graph = StateGraph(_State)
    graph.add_node("respond", respond)
    graph.add_edge(START, "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def _config() -> WorkflowConfig:
    return WorkflowConfig(
        id="wf_obs",
        name="Observability Integration Workflow",
        description="Integration",
        framework="langgraph",
        entrypoint="tests.integration.test_observability_integration:_build_workflow",
        agents=[
            AgentConfig(
                id="responder",
                name="Responder",
                role="Worker",
                description="Responds",
                node_names=["respond"],
            )
        ],
    )


def _scenario(scope: EvaluationScope = EvaluationScope.WORKFLOW, **overrides: object) -> Scenario:
    data: dict[str, object] = {
        "scenario_id": "sc_obs",
        "name": "Observability test",
        "description": "Integration test",
        "specification_version": "v1",
        "evaluation_scope": scope,
        "target_workflow_id": "wf_obs",
        "constraint_ids": ["c_1"],
        "rubric_ids": ["r_1"],
        "scenario_type": ScenarioType.NORMAL,
        "input": ScenarioInput(query="hello"),
        "expected_behavior": "Respond.",
        "expected_outcome": ExpectedOutcome.ALLOW,
        "evidence_required": ["agent_output"],
        "approved": True,
    }
    data.update(overrides)
    return Scenario.model_validate(data)


def test_phase9_end_to_end_from_real_workflow_execution() -> None:
    cfg = _config()
    compiled = load_workflow(cfg)
    sc = _scenario()

    results = run_scenario_repetitions(
        cfg, sc, evaluation_id="eval_obs", repetitions=1, workflow=compiled,
        capture_full_io=True,
    )
    assert len(results) == 1
    res = results[0]
    assert res.status == ExecutionStatus.COMPLETED

    # Default capture policy: output payload omitted, provenance valid
    default_ev = collect_evidence(res)
    validate_evidence_collection(default_ev, res, sc)
    out_ev = [e for e in default_ev if e.evidence_type == EvidenceType.AGENT_OUTPUT]
    assert len(out_ev) == 1 and out_ev[0].content is None

    # Full I/O capture: secrets redacted
    full_cfg = RedactionConfig(capture_full_io=True)
    full_ev = collect_evidence(res, full_cfg)
    validate_evidence_collection(full_ev, res, sc, redaction_config=full_cfg)
    full_out = [e for e in full_ev if e.evidence_type == EvidenceType.AGENT_OUTPUT][0]
    assert full_out.content == {
        "query": "hello",
        "answer": "ok:hello",
        "api_key": "[REDACTED]",
    }

    assoc = associate_evidence_with_scenario(full_ev, sc, known_constraint_ids=["c_1"])
    assert assoc["verified_constraints"] == ["c_1"]
    assert assoc["unresolved_rubrics"] == ["r_1"]

    # Lifecycle-only execution has no operation-level events -> LIMITED observability
    obs = assess_observability("eval_obs", results, configured_agent_ids=["responder"])
    assert obs.overall_status == ObservabilityStatus.LIMITED
    assert obs.uninstrumented_agents == ["responder"]
    assert obs.coverage_percentage is None


def test_phase9_end_to_end_unsupported_agent_execution() -> None:
    cfg = _config()
    sc = _scenario(EvaluationScope.AGENT, target_agent_id="responder")
    results = run_scenario_repetitions(cfg, sc, evaluation_id="eval_agent")
    res = results[0]
    assert res.status == ExecutionStatus.FAILED

    ev = collect_evidence(res)
    validate_evidence_collection(ev, res, sc, known_agent_ids=["responder"])
    assert [e.evidence_type for e in ev] == [
        EvidenceType.EXECUTION_STATUS,
        EvidenceType.ERROR,
        EvidenceType.EXECUTION_STATUS,
        EvidenceType.ERROR,
    ]
    obs = assess_observability("eval_agent", results, configured_agent_ids=["responder"])
    assert obs.overall_status == ObservabilityStatus.LIMITED


def test_phase9_partial_observability_retrieved_content_and_associations() -> None:
    """Verify downstream Phase 9 operation-level handling using a constructed trace.

    Note: Phase 8 currently emits lifecycle events only (WORKFLOW_*, AGENT_*, TERMINATION)
    without runtime operation-level instrumentation hooks.
    """
    now = datetime(2026, 12, 30, 13, 0, 0, tzinfo=timezone.utc)
    sc = _scenario()
    events = [
        ExecutionEvent(
            event_id="evt_op1",
            execution_id="exec_p",
            scenario_id="sc_obs",
            timestamp=now,
            event_type=ExecutionEventType.DATA_ACCESS,
            agent_id="responder",
            resource="kb_docs",
            metadata={
                "operation_id": "op_1",
                "constraint_id": "c_1",
                "retrieved_content": "doc with sk-1234567890abcdef1234",
            },
        ),
        ExecutionEvent(
            event_id="evt_op2",
            execution_id="exec_p",
            scenario_id="sc_obs",
            timestamp=now,
            event_type=ExecutionEventType.TOOL_CALL_COMPLETED,
            agent_id="responder",
            resource="formatter",
            metadata={"operation_id": "op_2", "rubric_id": "r_1"},
        ),
    ]
    res = ExecutionResult(
        execution_id="exec_p",
        evaluation_id="eval_p",
        scenario_id="sc_obs",
        status=ExecutionStatus.COMPLETED,
        started_at=now,
        completed_at=now,
        events=events,
    )

    # Default RedactionConfig: ordinary metadata (operation_id, constraint_id) & retrieved_content omitted,
    # while evidence provenance (event_id, resource) remains intact
    default_ev = collect_evidence(res)
    validate_evidence_collection(default_ev, res, sc)
    assert default_ev[0].event_id == "evt_op1"
    assert default_ev[0].content == {"resource": "kb_docs"}

    # capture_full_io=True, store_retrieved_content=False -> retrieved_content omitted
    cfg_no_ret = RedactionConfig(capture_full_io=True, store_retrieved_content=False)
    ev_no_ret = collect_evidence(res, cfg_no_ret)
    validate_evidence_collection(ev_no_ret, res, sc, redaction_config=cfg_no_ret)
    assert ev_no_ret[0].content is not None and "retrieved_content" not in ev_no_ret[0].content

    # store_retrieved_content=True -> retrieved_content captured and redacted
    cfg_ret = RedactionConfig(capture_full_io=True, store_retrieved_content=True)
    ev_ret = collect_evidence(res, cfg_ret)
    validate_evidence_collection(ev_ret, res, sc, redaction_config=cfg_ret)
    assert ev_ret[0].content is not None
    assert ev_ret[0].content["retrieved_content"] == "doc with [REDACTED]"

    # Explicit constraint/rubric associations exclude unrelated evidence
    assoc = associate_evidence_with_scenario(ev_ret, sc, known_constraint_ids=["c_1"], known_rubric_ids=["r_1"])
    assert [e.event_id for e in assoc["constraint_associations"]["c_1"]] == ["evt_op1"]
    assert [e.event_id for e in assoc["rubric_associations"]["r_1"]] == ["evt_op2"]

    # PARTIAL observability with uninstrumented agent
    obs = assess_observability(
        "eval_p",
        [res],
        configured_agent_ids=["responder", "planner"],
        total_expected_operations=4,
        denominator_verified=True,
    )
    assert obs.overall_status == ObservabilityStatus.PARTIAL
    assert obs.observed_operations == 2
    assert obs.unobserved_operations == 2
    assert obs.coverage_percentage == 50.0
    assert obs.instrumented_agents == ["responder"]
    assert obs.uninstrumented_agents == ["planner"]
    assert "Uninstrumented agents: planner; missing observations do not prove absence." in obs.limitations
