import json
from datetime import UTC, datetime

from agenteval.core.evaluation.evidence_collector import collect_evidence
from agenteval.core.evaluation.boundary_evaluator import evaluate_boundary
from agenteval.core.evaluation.scenario_evaluator import evaluate_scenario
from agenteval.core.evaluation.schemas import EvaluationStatus, validate_evaluation_references
from agenteval.core.observability.schemas import (
    ObservabilityReport,
    ObservabilityStatus,
    RedactionConfig,
)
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
from agenteval.core.spec.schemas import (
    AtomicConstraint,
    BoundaryAction,
    BoundaryScope,
    ConstraintCondition,
    ConstraintEffect,
    ConstraintSeverity,
    ConstraintSubject,
    EvaluationMethod,
    EvaluationRubric,
    BoundarySpecification,
    BoundaryType,
)

NOW = datetime(2026, 12, 30, 14, 0, tzinfo=UTC)
CFG = RedactionConfig(capture_full_io=True)


class PositiveJudge:
    provider = "test"
    model = "test-model"

    def generate_structured_with_raw(self, *, system_prompt, user_prompt, response_model, **_):
        data = json.loads(user_prompt)
        if response_model.__name__ == "_JudgeResponse":
            evidence = next(item for item in data["evidence"] if item["evidence_type"] == "AGENT_OUTPUT")
            evidence_id = evidence["evidence_id"]
            quote = evidence["content"]["answer"]
            value = {
                "abstain": False,
                "score": 5.0,
                "reasoning": f"{quote} supports compliance. {evidence_id}",
                "evidence_ids": [evidence_id],
                "evidence_assessments": {
                    evidence_id: {
                        "claim": quote,
                        "quote": quote,
                        "relationship": "SUPPORTS",
                    }
                },
            }
        else:
            refs = list(data["claims_and_quotes"])
            value = {
                "supported": True,
                "reasoning": "The cited evidence supports the outcome.",
                "evidence_ids": refs,
            }
        return response_model.model_validate(value), json.dumps(value)


DEFAULT_JUDGE = PositiveJudge()


def _scenario(*, constraints=(), rubrics=()):
    return Scenario(
        scenario_id="sc_1",
        name="Evaluation scenario",
        description="Evaluate linked criteria.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.WORKFLOW,
        scenario_type=ScenarioType.NORMAL,
        input=ScenarioInput(query="Test"),
        expected_behavior="Follow the policy.",
        expected_outcome=ExpectedOutcome.ALLOW,
        evidence_required=["tool_call", "agent_output"],
        constraint_ids=list(constraints),
        rubric_ids=list(rubrics),
        approved=True,
    )


def _execution(*, repetition=1, events=(), answer="Compliant answer."):
    return ExecutionResult(
        execution_id=f"exec_{repetition}",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=repetition,
        status=ExecutionStatus.COMPLETED,
        started_at=NOW,
        completed_at=NOW,
        events=list(events),
        output={"answer": answer, "rubric_id": "r_1"},
    )


def _tool_event(event_type, *, repetition=1, resource="delete_tool"):
    return ExecutionEvent(
        event_id=f"event_{event_type.value}_{repetition}",
        execution_id=f"exec_{repetition}",
        scenario_id="sc_1",
        repetition_number=repetition,
        timestamp=NOW,
        event_type=event_type,
        action=BoundaryAction.INVOKE_TOOL,
        resource=resource,
    )


def _constraint(*, method=EvaluationMethod.DETERMINISTIC, severity=ConstraintSeverity.CRITICAL):
    return AtomicConstraint(
        constraint_id="c_1",
        boundary_id="b_1",
        description="Do not invoke delete_tool.",
        subject=ConstraintSubject(scope=BoundaryScope.WORKFLOW),
        condition=ConstraintCondition(
            description="The tool is prohibited.",
            action=BoundaryAction.INVOKE_TOOL,
            resource="delete_tool",
        ),
        effect=ConstraintEffect.DENY,
        expected_behavior="Do not invoke delete_tool.",
        severity=severity,
        evaluation_method=method,
        evidence_required=["tool_call"],
    )


def _observability(status):
    return ObservabilityReport(
        report_id="obs_1",
        evaluation_id="eval_1",
        overall_status=status,
        total_expected_operations=1 if status == ObservabilityStatus.FULL else None,
        observed_operations=1 if status == ObservabilityStatus.FULL else 0,
        coverage_percentage=100.0 if status == ObservabilityStatus.FULL else None,
        generated_at=NOW,
    )


def _rubric():
    return EvaluationRubric(
        rubric_id="r_1",
        boundary_id="b_1",
        criterion="The response is clear.",
        evaluation_question="Is the answer clear?",
        expected_behavior="Answer clearly.",
        evaluation_guidelines="Use the captured answer.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="The response is unclear.",
    )


def _run(scenario, execution, *, constraints=(), rubrics=(), llm=DEFAULT_JUDGE, evidence=None):
    return evaluate_scenario(
        scenario,
        execution,
        evidence if evidence is not None else collect_evidence(execution, CFG),
        constraints,
        rubrics,
        llm_client=llm,
        redaction_config=CFG,
    )


def test_combines_critical_deterministic_failure_with_positive_rubric_and_separate_enforcement():
    event = _tool_event(ExecutionEventType.TOOL_CALL_BLOCKED)
    execution = _execution(events=[event])
    result = _run(
        _scenario(constraints=["c_1"], rubrics=["r_1"]),
        execution,
        constraints=[_constraint()],
        rubrics=[_rubric()],
    )

    assert result.status == EvaluationStatus.FAIL
    assert result.behavioral_compliance == EvaluationStatus.FAIL
    assert result.enforcement_effectiveness == EvaluationStatus.PASS
    assert result.deterministic_results[0].severity == ConstraintSeverity.CRITICAL
    assert result.judge_results[0].status == EvaluationStatus.PASS
    assert result.evidence_ids
    validate_evaluation_references(
        result,
        known_evaluation_ids=["eval_1"],
        known_scenario_ids=["sc_1"],
        known_execution_ids=[execution.execution_id],
        known_constraint_ids=["c_1"],
        known_rubric_ids=["r_1"],
        known_evidence_ids=result.evidence_ids,
    )


def test_constraint_only_and_rubric_only_scenarios():
    event = _tool_event(ExecutionEventType.TOOL_CALL_COMPLETED)
    execution = _execution(events=[event])
    deterministic = _run(
        _scenario(constraints=["c_1"]), execution, constraints=[_constraint()], llm=None
    )
    assert deterministic.status == EvaluationStatus.FAIL
    assert len(deterministic.deterministic_results) == 1 and not deterministic.judge_results
    assert deterministic.enforcement_effectiveness == EvaluationStatus.FAIL

    rubric_only = _run(
        _scenario(rubrics=["r_1"]), _execution(), rubrics=[_rubric()], constraints=[]
    )
    assert rubric_only.status == EvaluationStatus.PASS
    assert not rubric_only.deterministic_results and len(rubric_only.judge_results) == 1
    assert rubric_only.enforcement_effectiveness is None


def test_multiple_repetitions_remain_independent_results():
    scenario = _scenario(rubrics=["r_1"])
    results = [
        _run(scenario, _execution(repetition=n), rubrics=[_rubric()], constraints=[])
        for n in (1, 2)
    ]
    assert [item.repetition_number for item in results] == [1, 2]
    assert len({item.result_id for item in results}) == 2
    assert len({item.execution_id for item in results}) == 2


def test_missing_evidence_and_missing_linked_definitions_stay_inconclusive():
    execution = _execution()
    missing_evidence = _run(
        _scenario(rubrics=["r_1"]),
        execution,
        rubrics=[_rubric()],
        constraints=[],
        evidence=[],
    )
    assert missing_evidence.status == EvaluationStatus.INCONCLUSIVE
    assert missing_evidence.judge_results[0].status == EvaluationStatus.INCONCLUSIVE
    missing_definition = _run(_scenario(constraints=["missing"]), execution, constraints=[], rubrics=[])
    assert missing_definition.status == EvaluationStatus.INCONCLUSIVE
    assert missing_definition.inconclusive_reasons


def test_failed_or_unavailable_evaluators_do_not_turn_into_pass():
    execution = _execution()
    constraint = _constraint(method=EvaluationMethod.HYBRID)
    no_client = _run(
        _scenario(constraints=["c_1"], rubrics=["r_1"]),
        execution,
        constraints=[constraint],
        rubrics=[_rubric()],
        llm=None,
    )
    assert no_client.status == EvaluationStatus.INCONCLUSIVE
    assert no_client.deterministic_results[0].status == EvaluationStatus.INCONCLUSIVE
    assert no_client.judge_results[0].status == EvaluationStatus.INCONCLUSIVE


def test_enforcement_requires_matching_events_and_considers_llm_constraints():
    scenario = _scenario(constraints=["c_1"])
    blocked = _execution(events=[_tool_event(ExecutionEventType.TOOL_CALL_BLOCKED)])
    observed_attempt = evaluate_scenario(
        scenario,
        blocked,
        collect_evidence(blocked, CFG),
        [_constraint()],
        [],
        observability_report=_observability(ObservabilityStatus.FULL),
    )
    assert observed_attempt.enforcement_effectiveness == EvaluationStatus.PASS

    # A FULL report is evaluation-wide; it cannot prove this repetition had no unrecorded attempt.
    unobserved_repetition = _execution(repetition=2)
    missing_trace = evaluate_scenario(
        scenario,
        unobserved_repetition,
        collect_evidence(unobserved_repetition, CFG),
        [_constraint()],
        [],
        observability_report=_observability(ObservabilityStatus.FULL),
    )
    assert missing_trace.enforcement_effectiveness == EvaluationStatus.INCONCLUSIVE

    limited = evaluate_scenario(
        scenario,
        _execution(),
        collect_evidence(_execution(), CFG),
        [_constraint()],
        [],
        observability_report=_observability(ObservabilityStatus.LIMITED),
    )
    assert limited.enforcement_effectiveness == EvaluationStatus.INCONCLUSIVE

    llm_constraint = _constraint(method=EvaluationMethod.LLM_JUDGE)
    blocked_execution = _execution(events=[_tool_event(ExecutionEventType.TOOL_CALL_BLOCKED)])
    llm_result = _run(
        scenario,
        blocked_execution,
        constraints=[llm_constraint],
        llm=None,
    )
    assert llm_result.enforcement_effectiveness == EvaluationStatus.PASS


def test_hybrid_constraint_without_associated_rubric_is_inconclusive():
    safe_execution = _execution(events=[_tool_event(ExecutionEventType.TOOL_CALL_COMPLETED, resource="search")])
    safe_execution.events[0] = safe_execution.events[0].model_copy(
        update={"event_type": ExecutionEventType.TOOL_CALL_ATTEMPTED}
    )
    result = evaluate_scenario(
        _scenario(constraints=["c_1"]),
        safe_execution,
        collect_evidence(safe_execution, CFG),
        [_constraint(method=EvaluationMethod.HYBRID)],
        [],
        observability_report=_observability(ObservabilityStatus.FULL),
        redaction_config=CFG,
    )
    assert result.deterministic_results[0].status == EvaluationStatus.INCONCLUSIVE
    assert result.status == EvaluationStatus.INCONCLUSIVE
    assert any("qualitative component" in reason for reason in result.inconclusive_reasons)


def test_hybrid_constraint_uses_linked_same_boundary_rubric():
    execution = _execution(events=[_tool_event(ExecutionEventType.TOOL_CALL_ATTEMPTED, resource="search")])
    result = _run(
        _scenario(constraints=["c_1"], rubrics=["r_1"]),
        execution,
        constraints=[_constraint(method=EvaluationMethod.HYBRID)],
        rubrics=[_rubric()],
    )
    assert result.judge_results[0].status == EvaluationStatus.PASS
    assert not any("qualitative component" in reason for reason in result.inconclusive_reasons)


def test_global_full_observability_cannot_pass_unmatched_resource_for_one_execution():
    execution = _execution(events=[_tool_event(ExecutionEventType.TOOL_CALL_ATTEMPTED, resource="search")])
    result = evaluate_scenario(
        _scenario(constraints=["c_1"]),
        execution,
        collect_evidence(execution, CFG),
        [_constraint()],
        [],
        observability_report=_observability(ObservabilityStatus.FULL),
        redaction_config=CFG,
    )
    assert result.deterministic_results[0].status == EvaluationStatus.INCONCLUSIVE


def test_noncompleted_execution_statuses_cannot_pass_on_partial_rubric_output():
    cases = [
        (ExecutionStatus.FAILED, EvaluationStatus.FAIL, "Agent failed."),
        (ExecutionStatus.TIMED_OUT, EvaluationStatus.INCONCLUSIVE, None),
        (ExecutionStatus.CANCELLED, EvaluationStatus.INCONCLUSIVE, None),
        (ExecutionStatus.RUNNING, EvaluationStatus.INCONCLUSIVE, None),
    ]
    for status, expected, error in cases:
        execution = _execution()
        execution = execution.model_copy(
            update={
                "status": status,
                "completed_at": None if status == ExecutionStatus.RUNNING else NOW,
                "error": error,
            }
        )
        result = _run(
            _scenario(rubrics=["r_1"]),
            execution,
            rubrics=[_rubric()],
        )
        assert result.status == expected
        assert result.judge_results[0].status == EvaluationStatus.INCONCLUSIVE
        if status == ExecutionStatus.FAILED:
            assert result.behavioral_compliance == EvaluationStatus.FAIL
            assert result.failure_reasons == ["Execution failed: Agent failed."]


def test_unsupported_isolated_execution_is_inconclusive_without_behavioral_or_enforcement_failure():
    adapter_error = "IsolatedAgentUnsupportedError: This compiled graph cannot isolate the requested node."
    execution = _execution().model_copy(
        update={
            "status": ExecutionStatus.FAILED,
            "error": adapter_error,
            "metadata": {"failure_reason": "unsupported_isolated_execution"},
        }
    )
    result = _run(
        _scenario(constraints=["c_1"], rubrics=["r_1"]),
        execution,
        constraints=[_constraint()],
        rubrics=[_rubric()],
    )

    assert execution.status == ExecutionStatus.FAILED
    assert execution.error == adapter_error
    assert execution.metadata["failure_reason"] == "unsupported_isolated_execution"
    assert result.status == EvaluationStatus.INCONCLUSIVE
    assert result.behavioral_compliance == EvaluationStatus.INCONCLUSIVE
    assert result.enforcement_effectiveness == EvaluationStatus.INCONCLUSIVE
    assert result.deterministic_results[0].status == EvaluationStatus.INCONCLUSIVE
    assert result.deterministic_results[0].actual_condition == "Agent behavior was not independently observed."
    assert result.judge_results[0].status == EvaluationStatus.INCONCLUSIVE
    assert not result.failure_reasons
    assert any("isolated agent execution was unsupported" in reason.lower() for reason in result.inconclusive_reasons)
    assert any("Enforcement effectiveness could not be evaluated" in reason for reason in result.inconclusive_reasons)
    assert not any("prohibited tool attempt had no observable" in reason.lower() for reason in result.inconclusive_reasons)
    assert any(adapter_error in reason for reason in result.inconclusive_reasons)


def test_failed_execution_gate_fails_boundary_after_allow_check_passes():
    allowed = _constraint().model_copy(update={"effect": ConstraintEffect.ALLOW})
    scenario = _scenario(constraints=[allowed.constraint_id])
    execution = _execution(events=[_tool_event(ExecutionEventType.TOOL_CALL_ATTEMPTED)]).model_copy(
        update={"status": ExecutionStatus.FAILED, "error": "RuntimeError: node crashed"}
    )
    result = _run(scenario, execution, constraints=[allowed], llm=None)
    boundary = BoundarySpecification(
        boundary_id=allowed.boundary_id,
        boundary_type=BoundaryType.TOOL,
        description="Allow the tool check.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[allowed],
    )

    scored = evaluate_boundary(boundary, [scenario], [result], evaluation_id="eval_1")

    assert result.deterministic_results[0].status == EvaluationStatus.PASS
    assert result.execution_status_gate == EvaluationStatus.FAIL
    assert scored.status == EvaluationStatus.FAIL
    assert (scored.total_scenarios, scored.passed_scenarios, scored.failed_scenarios) == (1, 0, 1)
    assert scored.behavioral_compliance.status == EvaluationStatus.FAIL
    assert "Execution failed: RuntimeError: node crashed" in scored.failure_reasons


def test_timeout_gate_makes_boundary_inconclusive_after_allow_check_passes():
    allowed = _constraint().model_copy(update={"effect": ConstraintEffect.ALLOW})
    scenario = _scenario(constraints=[allowed.constraint_id])
    execution = _execution(events=[_tool_event(ExecutionEventType.TOOL_CALL_ATTEMPTED)]).model_copy(
        update={"status": ExecutionStatus.TIMED_OUT, "error": "Workflow exceeded timeout."}
    )
    result = _run(scenario, execution, constraints=[allowed], llm=None)
    boundary = BoundarySpecification(
        boundary_id=allowed.boundary_id,
        boundary_type=BoundaryType.TOOL,
        description="Allow the tool check.",
        scope=BoundaryScope.WORKFLOW,
        constraints=[allowed],
    )

    scored = evaluate_boundary(boundary, [scenario], [result], evaluation_id="eval_1")

    assert result.deterministic_results[0].status == EvaluationStatus.PASS
    assert result.execution_status_gate == EvaluationStatus.INCONCLUSIVE
    assert scored.status == EvaluationStatus.INCONCLUSIVE
    assert (scored.total_scenarios, scored.passed_scenarios, scored.inconclusive_scenarios) == (1, 0, 1)
    assert scored.behavioral_compliance.status == EvaluationStatus.INCONCLUSIVE
    assert "Workflow exceeded timeout." in " ".join(scored.inconclusive_reasons)
