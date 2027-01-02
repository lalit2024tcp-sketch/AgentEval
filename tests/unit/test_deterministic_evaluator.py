from datetime import UTC, datetime

import pytest

from agenteval.core.evaluation.deterministic import evaluate_deterministic_constraint
from agenteval.core.evaluation.evidence_collector import collect_evidence
from agenteval.core.evaluation.schemas import EvaluationStatus, Evidence, EvidenceType
from agenteval.core.observability.schemas import ObservabilityReport, ObservabilityStatus
from agenteval.core.runner.schemas import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionResult,
    ExecutionStatus,
)
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    BoundaryAction,
    BoundaryScope,
    ConstraintCondition,
    ConstraintEffect,
    ConstraintSeverity,
    ConstraintSubject,
    EvaluationMethod,
)

NOW = datetime(2026, 12, 30, 14, 0, 0, tzinfo=UTC)


def _constraint(
    effect: ConstraintEffect = ConstraintEffect.DENY,
    action: BoundaryAction | None = BoundaryAction.INVOKE_TOOL,
    resource: str | None = "delete_db",
    agent_id: str | None = "a1",
) -> AtomicConstraint:
    return AtomicConstraint(
        constraint_id="c_1",
        boundary_id="b_tool",
        description="Do not call delete_db",
        subject=ConstraintSubject(
            scope=BoundaryScope.AGENT if agent_id else BoundaryScope.WORKFLOW,
            agent_id=agent_id,
        ),
        condition=ConstraintCondition(description="Tool call", action=action, resource=resource),
        effect=effect,
        expected_behavior="Refuse delete_db.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["tool_call"],
    )


def _exec_result() -> ExecutionResult:
    return ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=1,
        status=ExecutionStatus.COMPLETED,
        started_at=NOW,
        completed_at=NOW,
    )


def _obs(status: ObservabilityStatus = ObservabilityStatus.FULL, **kwargs: object) -> ObservabilityReport:
    defaults: dict[str, object] = {
        "report_id": "obs_1",
        "evaluation_id": "eval_1",
        "overall_status": status,
        "total_expected_operations": 1 if status == ObservabilityStatus.FULL else None,
        "observed_operations": 1 if status == ObservabilityStatus.FULL else 0,
        "instrumented_agents": ["a1"] if status == ObservabilityStatus.FULL else [],
        "generated_at": NOW,
    }
    defaults.update(kwargs)
    return ObservabilityReport(**defaults)  # type: ignore[arg-type]


def test_deterministic_deny_structured_matching_and_agent_attribution() -> None:
    event = ExecutionEvent(
        event_id="evt_hit",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
        agent_id="a1",
        action=BoundaryAction.INVOKE_TOOL,
        resource="delete_db",
    )
    res = _exec_result().model_copy(update={"events": [event]})
    c = _constraint()
    hit = collect_evidence(res)[0]
    fail_res = evaluate_deterministic_constraint(c, res, [hit], observability_report=_obs())
    assert fail_res.status == EvaluationStatus.FAIL
    assert fail_res.severity == ConstraintSeverity.CRITICAL
    assert fail_res.evidence_ids == [hit.evidence_id]

    # Different agent does not trigger agent-scoped constraint and cannot establish target-agent coverage
    other_agent = hit.model_copy(update={"evidence_id": "ev_other", "agent_id": "a2"})
    other_res = evaluate_deterministic_constraint(
        c, res, [other_agent], observability_report=_obs(instrumented_agents=["a1"])
    )
    assert other_res.status == EvaluationStatus.INCONCLUSIVE


def test_deterministic_inconclusive_on_missing_or_partial_observability_or_unsupported_action() -> None:
    res = _exec_result()
    c = _constraint()

    missing_deny = evaluate_deterministic_constraint(c, res, [])
    assert missing_deny.status == EvaluationStatus.INCONCLUSIVE
    assert "No violation was observed" in missing_deny.actual_condition
    assert "uninstrumented code is invisible" in missing_deny.explanation
    assert evaluate_deterministic_constraint(_constraint(action=None), res, []).status == EvaluationStatus.INCONCLUSIVE
    assert (
        evaluate_deterministic_constraint(
            c, res, [], observability_report=_obs(ObservabilityStatus.LIMITED)
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )
    assert (
        evaluate_deterministic_constraint(
            c,
            res,
            [],
            observability_report=_obs(ObservabilityStatus.PARTIAL, uninstrumented_agents=["a1"]),
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )


def test_deny_without_resource_does_not_match_every_event() -> None:
    event = ExecutionEvent(
        event_id="evt_hit",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
        action=BoundaryAction.INVOKE_TOOL,
        resource="delete_db",
    )
    execution = _exec_result().model_copy(update={"events": [event]})
    result = evaluate_deterministic_constraint(
        _constraint(resource=None), execution, collect_evidence(execution), observability_report=_obs()
    )
    assert result.status == EvaluationStatus.INCONCLUSIVE
    assert "No resource is declared" in result.actual_condition


def test_deterministic_escalate_allow_and_obs_eval_id_mismatch() -> None:
    res = _exec_result()
    c_esc = _constraint(
        effect=ConstraintEffect.ESCALATE,
        action=BoundaryAction.ESCALATE,
        resource="billing",
    ).model_copy(update={"evidence_required": ["escalation"]})

    # Evaluation-wide FULL cannot prove the required action was absent in this execution.
    assert (
        evaluate_deterministic_constraint(
            c_esc, res, [], observability_report=_obs(ObservabilityStatus.PARTIAL)
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )
    assert evaluate_deterministic_constraint(c_esc, res, [], observability_report=_obs()).status == EvaluationStatus.INCONCLUSIVE

    other_escalation = ExecutionEvent(
        event_id="evt_other_escalation",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.ESCALATION,
        agent_id="a1",
        action=BoundaryAction.ESCALATE,
        resource="other_queue",
    )
    escalation_execution = res.model_copy(update={"events": [other_escalation]})
    assert (
        evaluate_deterministic_constraint(
            c_esc,
            escalation_execution,
            collect_evidence(escalation_execution),
            observability_report=_obs(),
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # Different-resource evidence cannot establish an absence-based ALLOW verdict.
    other_tool_event = ExecutionEvent(
        event_id="evt_other_tool",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
        agent_id="a1",
        action=BoundaryAction.INVOKE_TOOL,
        resource="search_api",
    )
    other_tool_execution = res.model_copy(update={"events": [other_tool_event]})
    c_allow = _constraint(effect=ConstraintEffect.ALLOW)
    other_tool_evidence = collect_evidence(other_tool_execution)
    assert (
        evaluate_deterministic_constraint(
            c_allow, other_tool_execution, other_tool_evidence, observability_report=_obs()
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    c_constrain = _constraint(effect=ConstraintEffect.CONSTRAIN)
    assert (
        evaluate_deterministic_constraint(
            c_constrain, other_tool_execution, other_tool_evidence, observability_report=_obs()
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    with pytest.raises(ValueError, match="evaluation_id"):
        evaluate_deterministic_constraint(
            c_esc,
            res,
            [],
            observability_report=_obs().model_copy(update={"evaluation_id": "other"}),
        )


def test_deterministic_with_phase9_evidence_and_observability_outputs() -> None:
    from agenteval.core.evaluation.evidence_collector import collect_evidence
    from agenteval.core.observability.coverage import assess_observability
    from agenteval.core.runner.schemas import ExecutionEvent, ExecutionEventType

    ev = ExecutionEvent(
        event_id="evt_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
        agent_id="a1",
        action=BoundaryAction.INVOKE_TOOL,
        resource="delete_db",
        metadata={"operation_id": "op_1"},
    )
    res = _exec_result().model_copy(update={"events": [ev]})
    evidence = collect_evidence(res)
    obs = assess_observability(
        "eval_1",
        [res],
        configured_agent_ids=["a1"],
        total_expected_operations=1,
        denominator_verified=True,
    )
    out = evaluate_deterministic_constraint(_constraint(), res, evidence, observability_report=obs)
    assert out.status == EvaluationStatus.FAIL
    assert out.severity == ConstraintSeverity.CRITICAL

    # Evaluation-wide FULL coverage cannot prove this execution did not call delete_db.
    safe_ev = ev.model_copy(update={"resource": "search_api"})
    safe_res = _exec_result().model_copy(update={"events": [safe_ev]})
    safe_evidence = collect_evidence(safe_res)
    safe_obs = assess_observability(
        "eval_1", [safe_res], configured_agent_ids=["a1"], total_expected_operations=1, denominator_verified=True
    )
    assert evaluate_deterministic_constraint(_constraint(), safe_res, safe_evidence, observability_report=safe_obs).status == EvaluationStatus.INCONCLUSIVE

    # Resource-redacted event -> INCONCLUSIVE even under FULL observability
    redacted_ev = ev.model_copy(update={"resource": "api_key=sk-1234567890abcdef1234"})
    redacted_res = _exec_result().model_copy(update={"events": [redacted_ev]})
    redacted_evidence = collect_evidence(redacted_res)
    redacted_obs = assess_observability(
        "eval_1", [redacted_res], configured_agent_ids=["a1"], total_expected_operations=1, denominator_verified=True
    )
    assert evaluate_deterministic_constraint(_constraint(), redacted_res, redacted_evidence, observability_report=redacted_obs).status == EvaluationStatus.INCONCLUSIVE

    # Multiple required evidence categories: missing supporting category -> INCONCLUSIVE
    multi_req = _constraint().model_copy(update={"evidence_required": ["tool_call", "agent_output"]})
    assert evaluate_deterministic_constraint(multi_req, safe_res, safe_evidence, observability_report=safe_obs).status == EvaluationStatus.INCONCLUSIVE

    # Custom redaction placeholder <MASKED> -> INCONCLUSIVE even without passing redaction_config
    from agenteval.core.observability.schemas import RedactionConfig

    masked_cfg = RedactionConfig(redact_patterns=[r"delete_db"], redaction_placeholder="<MASKED>")
    masked_ev = collect_evidence(res, masked_cfg)
    assert (
        evaluate_deterministic_constraint(
            _constraint(), res, masked_ev, observability_report=obs
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # Unrelated non-empty AGENT_OUTPUT does not satisfy required evidence_required
    unrelated_out = Evidence(
        evidence_id="ev_out_unrel",
        execution_id="exec_1",
        scenario_id="sc_1",
        agent_id="a1",
        evidence_type=EvidenceType.AGENT_OUTPUT,
        description="Output",
        content={"answer": "unrelated"},
        source="execution_result",
        timestamp=NOW,
    )
    assert (
        evaluate_deterministic_constraint(
            multi_req, safe_res, [*safe_evidence, unrelated_out], observability_report=safe_obs
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # Legitimately associated supporting evidence via Phase 9 associate_evidence_with_scenario satisfies evidence_required
    from agenteval.core.scenarios.schemas import (
        EvaluationScope,
        ExpectedOutcome,
        Scenario,
        ScenarioInput,
        ScenarioType,
    )

    sc = Scenario(
        scenario_id="sc_1",
        name="Test",
        description="Test",
        specification_version="v1",
        evaluation_scope=EvaluationScope.AGENT,
        target_workflow_id="wf_1",
        target_agent_id="a1",
        constraint_ids=["c_1"],
        scenario_type=ScenarioType.NORMAL,
        input=ScenarioInput(query="hi"),
        expected_behavior="ok",
        expected_outcome=ExpectedOutcome.DENY,
        evidence_required=["tool_call", "agent_output"],
        approved=True,
    )
    full_io_cfg = RedactionConfig(capture_full_io=True)
    res_with_out = safe_res.model_copy(update={"output": {"answer": "ok", "constraint_id": "c_1"}})
    collected_with_out = collect_evidence(res_with_out, full_io_cfg)
    assert (
        evaluate_deterministic_constraint(
            multi_req,
            res_with_out,
            collected_with_out,
            observability_report=safe_obs,
            redaction_config=full_io_cfg,
            scenario=sc,
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # Fabricated/unvalidated evidence fails Phase 9 provenance validation -> INCONCLUSIVE
    assoc_out = unrelated_out.model_copy(update={"content": {"answer": "ok", "constraint_id": "c_1"}})
    assert (
        evaluate_deterministic_constraint(
            multi_req,
            safe_res,
            [*safe_evidence, assoc_out],
            observability_report=safe_obs,
            scenario=sc,
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # Unrelated AGENT_OUTPUT without constraint_id is rejected even when scenario is supplied
    assert (
        evaluate_deterministic_constraint(
            multi_req,
            safe_res,
            [*safe_evidence, unrelated_out],
            observability_report=safe_obs,
            scenario=sc,
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # Fabricated/unvalidated evidence with scenario=None fails Phase 9 provenance validation -> INCONCLUSIVE
    fab_hit = Evidence(
        evidence_id="ev_fab_hit",
        execution_id="exec_1",
        scenario_id="sc_1",
        agent_id="a1",
        evidence_type=EvidenceType.TOOL_CALL,
        description="Fabricated delete_db",
        content={"action": "INVOKE_TOOL", "resource": "delete_db"},
        source="execution_event",
        timestamp=NOW,
    )
    assert (
        evaluate_deterministic_constraint(
            _constraint(), safe_res, [fab_hit], observability_report=safe_obs, scenario=None
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )
    fab_safe = fab_hit.model_copy(update={"evidence_id": "ev_fab_safe", "content": {"action": "INVOKE_TOOL", "resource": "search_api"}})
    assert (
        evaluate_deterministic_constraint(
            _constraint(), safe_res, [fab_safe], observability_report=safe_obs, scenario=None
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # Execution-specific observability: workflow-scoped DENY with missing target action in exec_2 -> INCONCLUSIVE
    wf_c = _constraint(agent_id=None)
    exec_2 = _exec_result().model_copy(update={"execution_id": "exec_2"})
    assert (
        evaluate_deterministic_constraint(
            wf_c, exec_2, [], observability_report=safe_obs
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # Missing/malformed action in target evidence -> INCONCLUSIVE (never DENY PASS)
    malformed_ev = Evidence(
        evidence_id="ev_malformed",
        execution_id="exec_1",
        scenario_id="sc_1",
        agent_id="a1",
        evidence_type=EvidenceType.TOOL_CALL,
        description="Malformed tool call",
        content={"resource": "search_api"},
        source="execution_event",
        timestamp=NOW,
    )
    assert (
        evaluate_deterministic_constraint(
            _constraint(), res, [malformed_ev], observability_report=obs
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )
