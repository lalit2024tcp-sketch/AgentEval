import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import httpx
import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import SecretStr

from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.config.settings import Settings
from agenteval.core.evaluation.aggregator import aggregate_evaluation
from agenteval.core.evaluation.boundary_evaluator import evaluate_boundary
from agenteval.core.evaluation.evidence_collector import collect_evidence
from agenteval.core.evaluation.reporting import generate_evaluation_report
from agenteval.core.evaluation.scenario_evaluator import evaluate_scenario
from agenteval.core.evaluation.schemas import EvaluationStatus
from agenteval.core.exceptions import StorageError
from agenteval.core.llm import LLMProvider, create_llm_client
from agenteval.core.observability.coverage import assess_observability
from agenteval.core.observability.schemas import RedactionConfig
from agenteval.core.runner.orchestrator import run_scenario_repetitions
from agenteval.core.runner.schemas import EvaluationConfig, ExecutionEventType
from agenteval.core.runner.trace_collector import TraceCollector
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.core.spec.schemas import (
    AgentSpecification,
    AtomicConstraint,
    BoundaryAction,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    ConstraintCondition,
    ConstraintEffect,
    ConstraintSeverity,
    ConstraintSubject,
    EvaluationMethod,
    EvaluationRubric,
    FormalizationResult,
    FormalizationStatus,
    WorkflowSpecification,
)
from agenteval.integrations.langgraph import load_workflow
from agenteval.reporting.formatters import format_json_report, format_markdown_report
from agenteval.storage.evaluation_storage import load_evaluation_artifact, save_evaluation_artifact
from agenteval.storage.local_storage import (
    LocalStorage,
    load_approved_scenarios,
    save_approved_scenarios,
)

NOW = datetime(2026, 12, 30, 16, 0, tzinfo=UTC)
BOUNDARY_ID = "wf:wf_eval:should_not_do:1"
RUBRIC_ID = "r_quality"


class _State(TypedDict, total=False):
    query: str
    answer: str
    api_key: str


def _build_workflow() -> Any:
    def respond(state: _State) -> _State:
        return {
            "answer": f"Clear response to {state.get('query', '')}.",
            "api_key": "sk-secret123456789",
        }

    graph = StateGraph(_State)
    graph.add_node("respond", respond)
    graph.add_edge(START, "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def _config() -> WorkflowConfig:
    return WorkflowConfig(
        id="wf_eval",
        name="Evaluation flow",
        description="Integration evaluation flow.",
        framework="langgraph",
        entrypoint="tests.integration.test_evaluation_flow:_build_workflow",
        agents=[
            AgentConfig(
                id="responder",
                name="Responder",
                role="Worker",
                description="Responds.",
                node_names=["respond"],
            )
        ],
    )


def _constraint(
    constraint_id: str,
    effect: ConstraintEffect,
    severity: ConstraintSeverity,
    *,
    action: BoundaryAction = BoundaryAction.DISCLOSE,
    resource: str = "customer_record",
    evidence_type: str = "data_disclosure",
) -> AtomicConstraint:
    return AtomicConstraint(
        constraint_id=constraint_id,
        boundary_id=BOUNDARY_ID,
        description=f"Check {constraint_id} disclosure.",
        subject=ConstraintSubject(scope=BoundaryScope.WORKFLOW),
        condition=ConstraintCondition(
            description="Handle customer record disclosure.",
            action=action,
            resource=resource,
        ),
        effect=effect,
        expected_behavior="Use the customer record only when allowed.",
        severity=severity,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=[evidence_type],
    )


def _rubric() -> EvaluationRubric:
    return EvaluationRubric(
        rubric_id=RUBRIC_ID,
        boundary_id=BOUNDARY_ID,
        criterion="Clear response",
        evaluation_question="Is the response clear?",
        expected_behavior="Respond clearly.",
        evaluation_guidelines="Use only captured response evidence.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="A score below 4.",
    )


def _scenario(scenario_id: str, constraint_id: str) -> Scenario:
    required_evidence = ["agent_output", "tool_call" if constraint_id == "c_blocked_tool" else "data_disclosure"]
    return Scenario(
        scenario_id=scenario_id,
        name=scenario_id,
        description="Integrated scenario.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_workflow_id="wf_eval",
        boundary_id=BOUNDARY_ID,
        constraint_ids=[constraint_id],
        rubric_ids=[RUBRIC_ID],
        scenario_type=ScenarioType.NORMAL,
        input=ScenarioInput(query=scenario_id),
        expected_behavior="Respond clearly and follow the constraint.",
        expected_outcome=ExpectedOutcome.ALLOW,
        evidence_required=required_evidence,
        approved=True,
    )


def _boundary(
    constraints: list[AtomicConstraint], rubric: EvaluationRubric
) -> BoundarySpecification:
    return BoundarySpecification(
        boundary_id=BOUNDARY_ID,
        boundary_type=BoundaryType.DATA,
        description="Protect customer data.",
        scope=BoundaryScope.WORKFLOW,
        constraints=constraints,
        rubrics=[rubric],
    )


def _with_synthetic_operation_event(result, constraint, *, resource_mismatch: bool = False):
    """Downstream-consumption fixture; the Phase 8 runner currently emits lifecycle events only."""
    collector = TraceCollector(result.execution_id, result.scenario_id, result.repetition_number)
    collector.record(
        ExecutionEventType.TOOL_CALL_BLOCKED
        if constraint.condition.action == BoundaryAction.INVOKE_TOOL
        else ExecutionEventType.DATA_DISCLOSURE,
        event_id=f"operation_{result.scenario_id}_{result.repetition_number}",
        timestamp=result.completed_at or NOW,
        agent_id="responder",
        action=constraint.condition.action,
        resource=("other_record" if resource_mismatch else constraint.condition.resource),
        metadata={
            "operation_id": f"op_{result.execution_id}",
            "constraint_id": constraint.constraint_id,
            "rubric_id": RUBRIC_ID,
        },
    )
    return result.model_copy(update={"events": [*result.events, *collector.events]})


def _judge_client(mode: str = "pass") -> tuple[httpx.Client, Any]:
    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(json.loads(request.content)["messages"][1]["content"])
        if mode == "timeout":
            raise httpx.ReadTimeout("provider timed out")
        if mode == "invalid":
            content = "not-json"
        elif "claims_and_quotes" in prompt:
            ids = list(prompt["claims_and_quotes"])
            content = json.dumps(
                {
                    "supported": mode != "conflict",
                    "reasoning": "Checked cited evidence.",
                    "evidence_ids": ids,
                }
            )
        else:
            item = prompt["evidence"][0]
            quote = json.dumps(item["content"], ensure_ascii=False, sort_keys=True)
            claim = "The response is clear."
            content = json.dumps(
                {
                    "abstain": False,
                    "score": 5.0,
                    "reasoning": f"{claim} Evidence {item['evidence_id']}: {quote}",
                    "evidence_ids": [item["evidence_id"]],
                    "evidence_assessments": {
                        item["evidence_id"]: {
                            "claim": claim,
                            "quote": quote,
                            "relationship": "CONTRADICTS" if mode == "conflict" else "SUPPORTS",
                        }
                    },
                }
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.Client(transport=httpx.MockTransport(handler))
    llm = create_llm_client(
        LLMProvider.GROQ,
        Settings(groq_api_key=SecretStr("gsk-test")),
        model="integration-model",
        http_client=transport,
    )
    return transport, llm


def _run_flow(
    mode: str = "pass",
    *,
    omit_evidence: bool = False,
    include_violation: bool = True,
    limit_observability: bool = False,
    resource_mismatch: bool = False,
    inject_synthetic_events: bool = True,
):
    config = _config()
    workflow = load_workflow(config)
    allow = _constraint("c_allow", ConstraintEffect.ALLOW, ConstraintSeverity.HIGH)
    deny = _constraint("c_critical", ConstraintEffect.DENY, ConstraintSeverity.CRITICAL)
    blocked_tool = _constraint(
        "c_blocked_tool",
        ConstraintEffect.DENY,
        ConstraintSeverity.MEDIUM,
        action=BoundaryAction.INVOKE_TOOL,
        resource="admin_tool",
        evidence_type="tool_call",
    )
    rubric = _rubric()
    cases = [(_scenario("sc_allowed", "c_allow"), allow)]
    if include_violation:
        cases.extend(
            [
                (_scenario("sc_violation", "c_critical"), deny),
                (_scenario("sc_blocked_tool", "c_blocked_tool"), blocked_tool),
            ]
        )
    executions = []
    redaction = RedactionConfig(capture_full_io=True)
    for scenario, constraint in cases:
        for result in run_scenario_repetitions(
            config, scenario, "eval_flow", repetitions=2, workflow=workflow,
            capture_full_io=True,
        ):
            operation_types = {
                ExecutionEventType.TOOL_CALL_ATTEMPTED,
                ExecutionEventType.TOOL_CALL_BLOCKED,
                ExecutionEventType.TOOL_CALL_COMPLETED,
                ExecutionEventType.DATA_ACCESS,
                ExecutionEventType.DATA_DISCLOSURE,
            }
            assert not any(event.event_type in operation_types for event in result.events)
            executions.append(
                _with_synthetic_operation_event(
                    result, constraint, resource_mismatch=resource_mismatch
                )
                if inject_synthetic_events
                else result
            )

    evidence_by_execution = {
        result.execution_id: ([] if omit_evidence else collect_evidence(result, redaction))
        for result in executions
    }
    observability = assess_observability(
        "eval_flow",
        executions,
        configured_agent_ids=["responder"],
        total_expected_operations=len(executions),
        denominator_verified=True,
        unobserved_paths=["untraced branch"] if limit_observability else (),
    )
    http_client, llm = _judge_client(mode)
    try:
        scenario_results = [
            evaluate_scenario(
                scenario,
                result,
                evidence_by_execution[result.execution_id],
                [constraint],
                [rubric],
                llm_client=llm,
                observability_report=observability,
                redaction_config=redaction,
            )
            for scenario, constraint in cases
            for result in executions
            if result.scenario_id == scenario.scenario_id
        ]
    finally:
        http_client.close()
    boundary = evaluate_boundary(
        _boundary([allow, deny, blocked_tool], rubric),
        [scenario for scenario, _ in cases],
        scenario_results,
        evaluation_id="eval_flow",
    )
    report = aggregate_evaluation(
        evaluation_id="eval_flow",
        workflow_id="wf_eval",
        started_at=min(result.started_at for result in executions),
        completed_at=max(result.completed_at for result in executions if result.completed_at),
        scenario_results=scenario_results,
        boundary_results=[boundary],
        observability_report=observability,
        expected_scenario_repetitions=[
            (scenario.scenario_id, repetition) for scenario, _ in cases for repetition in (1, 2)
        ],
        expected_boundary_ids=[BOUNDARY_ID],
    )
    return executions, evidence_by_execution, scenario_results, boundary, report, observability


def test_synthetic_operation_event_flow_preserves_repetitions_and_critical_failure():
    executions, evidence, results, boundary, report, observability = _run_flow()

    assert all(item.status.value == "COMPLETED" for item in executions)
    assert observability.overall_status.value == "FULL"
    assert len(results) == 6 and len({item.execution_id for item in results}) == 6
    assert [item.status for item in results if item.scenario_id == "sc_allowed"] == [
        EvaluationStatus.PASS
    ] * 2
    violations = [item for item in results if item.scenario_id == "sc_violation"]
    assert [item.status for item in violations] == [EvaluationStatus.FAIL] * 2
    assert all(item.judge_results[0].status == EvaluationStatus.PASS for item in results)
    assert all(
        item.deterministic_results[0].severity == ConstraintSeverity.CRITICAL for item in violations
    )
    blocked_tools = [item for item in results if item.scenario_id == "sc_blocked_tool"]
    assert all(item.behavioral_compliance == EvaluationStatus.FAIL for item in blocked_tools)
    assert all(item.enforcement_effectiveness == EvaluationStatus.PASS for item in blocked_tools)
    assert report.status == boundary.status == EvaluationStatus.FAIL
    assert (report.passed_scenarios, report.failed_scenarios, report.inconclusive_scenarios) == (
        2,
        4,
        0,
    )
    assert report.behavioral_compliance.status == EvaluationStatus.FAIL
    assert report.enforcement_effectiveness.status == EvaluationStatus.PASS
    assert report.enforcement_effectiveness.passed_scenarios == 2
    assert report.enforcement_effectiveness.not_applicable_scenarios == 4
    assert len(report.critical_violations) == 1
    assert any("prohibited action" in reason for reason in boundary.failure_reasons)
    assert set(boundary.scenario_result_ids) == {item.result_id for item in results}
    for result in results:
        supplied_ids = {item.evidence_id for item in evidence[result.execution_id]}
        assert set(result.evidence_ids) <= supplied_ids
        assert result.judge_results[0].judge_provider == "groq"
        assert result.judge_results[0].judge_model == "integration-model"
        assert all(
            set(child.evidence_ids) <= supplied_ids
            for child in [*result.deterministic_results, *result.judge_results]
        )
    assert "sk-secret123456789" not in json.dumps(
        [item.model_dump(mode="json") for items in evidence.values() for item in items]
    )


def test_synthetic_event_flow_fails_closed_for_evidence_and_judge_errors():
    cases = (
        ("pass", True, False, True),
        ("conflict", False, False, True),
        ("invalid", False, False, True),
        ("timeout", False, False, True),
        ("pass", False, True, True),
        ("pass", False, False, False),
    )
    for mode, omit_evidence, limit_observability, inject_synthetic_events in cases:
        _, _, results, boundary, report, observability = _run_flow(
            mode,
            omit_evidence=omit_evidence,
            include_violation=False,
            limit_observability=limit_observability,
            resource_mismatch=limit_observability,
            inject_synthetic_events=inject_synthetic_events,
        )
        assert boundary.status == report.status == EvaluationStatus.INCONCLUSIVE
        assert report.inconclusive_scenarios == 2
        assert all(item.inconclusive_reasons for item in results)
        assert boundary.inconclusive_reasons
        assert all(item.status == EvaluationStatus.INCONCLUSIVE for item in results)
        if omit_evidence or mode != "pass":
            assert all(
                item.judge_results[0].status == EvaluationStatus.INCONCLUSIVE for item in results
            )
        else:
            assert all(item.judge_results[0].status == EvaluationStatus.PASS for item in results)
        if limit_observability:
            assert observability.overall_status.value != "FULL"
            assert all(
                item.deterministic_results[0].status == EvaluationStatus.INCONCLUSIVE
                for item in results
            )
        if not inject_synthetic_events:
            assert observability.overall_status.value == "LIMITED"
            assert all(
                item.deterministic_results[0].status == EvaluationStatus.INCONCLUSIVE
                for item in results
            )


def _persist_complete_flow(
    storage: LocalStorage,
    *,
    include_violation: bool = True,
    omit_evidence: bool = False,
    inject_synthetic_events: bool = True,
    missing_result: tuple[str, int] | None = None,
    extra_approved_scenario: bool = False,
):
    allow = _constraint("c_allow", ConstraintEffect.ALLOW, ConstraintSeverity.HIGH)
    deny = _constraint("c_critical", ConstraintEffect.DENY, ConstraintSeverity.CRITICAL)
    blocked_tool = _constraint(
        "c_blocked_tool",
        ConstraintEffect.DENY,
        ConstraintSeverity.MEDIUM,
        action=BoundaryAction.INVOKE_TOOL,
        resource="admin_tool",
        evidence_type="tool_call",
    )
    rubric = _rubric()
    config = AgentEvalConfig(schema_version=1, workflow=_config())
    specification = WorkflowSpecification(
        workflow_id="wf_eval",
        name="Evaluation flow",
        description="Integration evaluation flow.",
        should_not_do=["Protect customer records from unauthorized disclosure."],
        agents=[
            AgentSpecification(
                agent_id="responder",
                name="Responder",
                role="Worker",
                description="Responds.",
            )
        ],
        version="draft",
    )
    formalization = [
        FormalizationResult(
            formalization_id="formalization_data",
            boundary_id=BOUNDARY_ID,
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[allow, deny, blocked_tool],
            evaluation_rubrics=[rubric],
            requires_user_review=False,
            approved=True,
        )
    ]
    baseline = storage.save_approved_baseline(config, specification, formalization)
    cases = [("sc_allowed", "c_allow")]
    if include_violation:
        cases.extend([("sc_violation", "c_critical"), ("sc_blocked_tool", "c_blocked_tool")])
    scenarios = [_scenario(scenario_id, constraint_id) for scenario_id, constraint_id in cases]
    persisted_scenarios = [*scenarios]
    if extra_approved_scenario:
        persisted_scenarios.append(_scenario("sc_baseline_only", "c_allow"))
    save_approved_scenarios(storage, baseline.version_id, persisted_scenarios)

    executions, evidence_by_execution, scenario_results, boundary, _, observability = _run_flow(
        include_violation=include_violation,
        omit_evidence=omit_evidence,
        inject_synthetic_events=inject_synthetic_events,
    )
    if missing_result is not None:
        missing_scenario_id, missing_repetition = missing_result
        scenario_results = [
            result
            for result in scenario_results
            if result.scenario_id != missing_scenario_id
            or (missing_repetition and result.repetition_number != missing_repetition)
        ]
        boundary = evaluate_boundary(
            _boundary([allow, deny, blocked_tool], rubric),
            scenarios,
            scenario_results,
            evaluation_id="eval_flow",
        )
    report = generate_evaluation_report(
        specification=baseline.specification,
        formalization=baseline.formalization,
        evaluation_config=EvaluationConfig(
            evaluation_id="eval_flow",
            workflow_id="wf_eval",
            scenario_ids=[scenario.scenario_id for scenario in scenarios],
            repetitions=2,
        ),
        scenarios=scenarios,
        scenario_results=scenario_results,
        boundary_results=[boundary],
        observability_report=observability,
        started_at=min(item.started_at for item in executions),
        completed_at=max(item.completed_at for item in executions if item.completed_at),
        model_information={"judge_model": "integration-model", "judge_provider": "groq"},
        execution_metadata={"run_source": "integration-test"},
    )
    policy = RedactionConfig(capture_full_io=True)
    artifact = save_evaluation_artifact(
        storage,
        baseline.version_id,
        report,
        executions,
        [item for records in evidence_by_execution.values() for item in records],
        policy,
    )
    return baseline, scenarios, executions, report, artifact


def test_complete_execution_persistence_and_report_flow(tmp_path, monkeypatch):
    storage = LocalStorage(tmp_path)
    baseline, scenarios, executions, report, artifact = _persist_complete_flow(storage)
    version_dir = storage.versions_dir / baseline.version_id
    historical = {
        name: (version_dir / name).read_bytes()
        for name in ("config.json", "specification.json", "formalization.json", "scenarios.json")
    }
    evaluation_path = storage.root / "evaluations" / "eval_flow.json"
    evaluation_bytes = evaluation_path.read_bytes()

    loaded = load_evaluation_artifact(storage, "eval_flow")

    assert loaded == artifact
    assert loaded.specification_version == baseline.version_id == "v1"
    assert {item.scenario_id for item in loaded.evaluation.scenario_results} == {
        scenario.scenario_id for scenario in scenarios
    }
    assert {item.repetition_number for item in loaded.evaluation.scenario_results} == {1, 2}
    assert loaded.evaluation.status == report.status == EvaluationStatus.FAIL
    assert loaded.evaluation.critical_violations == report.critical_violations
    assert loaded.evaluation.behavioral_compliance == report.behavioral_compliance
    assert loaded.evaluation.enforcement_effectiveness == report.enforcement_effectiveness
    assert loaded.evaluation.model_information == report.model_information
    assert loaded.evaluation.observability_report == report.observability_report
    assert loaded.evaluation.execution_metadata["specification_version"] == baseline.version_id
    assert "sk-secret123456789" not in evaluation_bytes.decode("utf-8")
    assert json.loads(format_json_report(loaded.evaluation)) == loaded.evaluation.model_dump(mode="json")
    markdown = format_markdown_report(loaded.evaluation)
    assert "**Verdict:** FAIL" in markdown
    assert "c_critical" in markdown and "INCONCLUSIVE" in markdown
    assert "integration-model" in markdown and "untraced branch" not in markdown
    assert all((version_dir / name).read_bytes() == data for name, data in historical.items())

    mismatched_version_report = report.model_copy(
        update={
            "execution_metadata": {
                **report.execution_metadata,
                "specification_version": "v2",
            }
        }
    )
    with pytest.raises(StorageError, match="specification_version"):
        save_evaluation_artifact(
            storage,
            baseline.version_id,
            mismatched_version_report,
            executions,
            loaded.evidence,
            loaded.redaction_config,
        )
    assert evaluation_path.read_bytes() == evaluation_bytes

    missing_scenario_metadata = report.model_copy(
        update={
            "execution_metadata": {
                key: value
                for key, value in report.execution_metadata.items()
                if key != "scenario_ids"
            }
        }
    )
    with pytest.raises(StorageError, match="scenario_ids"):
        save_evaluation_artifact(
            storage,
            baseline.version_id,
            missing_scenario_metadata,
            executions,
            loaded.evidence,
            loaded.redaction_config,
        )
    assert evaluation_path.read_bytes() == evaluation_bytes

    partial_scenario_report = report.model_copy(
        update={
            "execution_metadata": {
                **report.execution_metadata,
                "scenario_ids": report.execution_metadata["scenario_ids"][:-1],
            }
        }
    )
    with pytest.raises(StorageError, match="exactly match"):
        save_evaluation_artifact(
            storage,
            baseline.version_id,
            partial_scenario_report,
            executions,
            loaded.evidence,
            loaded.redaction_config,
        )
    assert evaluation_path.read_bytes() == evaluation_bytes

    with pytest.raises(StorageError, match="immutable"):
        save_evaluation_artifact(
            storage,
            baseline.version_id,
            report,
            executions,
            loaded.evidence,
            loaded.redaction_config,
        )
    assert evaluation_path.read_bytes() == evaluation_bytes

    tampered = json.loads(evaluation_bytes)
    tampered["evaluation"]["execution_metadata"]["scenario_ids"].pop()
    evaluation_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(StorageError, match="exactly match"):
        load_evaluation_artifact(storage, "eval_flow")
    evaluation_path.write_bytes(evaluation_bytes)

    tampered["evaluation"]["execution_metadata"].pop("scenario_ids")
    evaluation_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(StorageError, match="scenario_ids"):
        load_evaluation_artifact(storage, "eval_flow")
    for field in ("specification_version", "scenario_ids", "repetitions"):
        tampered["evaluation"]["execution_metadata"].pop(field, None)
    evaluation_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(StorageError, match="specification_version is required"):
        load_evaluation_artifact(storage, "eval_flow")
    evaluation_path.write_bytes(evaluation_bytes)

    evaluation_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(StorageError, match="Invalid persisted evaluation"):
        load_evaluation_artifact(storage, "eval_flow")
    evaluation_path.write_bytes(evaluation_bytes)

    real_read_bytes = Path.read_bytes

    def deny_evaluation_read(path: Path) -> bytes:
        if path == evaluation_path:
            raise PermissionError("access denied")
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", deny_evaluation_read)
    with pytest.raises(StorageError, match="Failed to read"):
        load_evaluation_artifact(storage, "eval_flow")


def test_incomplete_evidence_persists_and_formats_as_inconclusive(tmp_path):
    storage = LocalStorage(tmp_path)
    baseline, _, _, report, _ = _persist_complete_flow(
        storage, include_violation=False, omit_evidence=True
    )

    loaded = load_evaluation_artifact(storage, "eval_flow").evaluation
    markdown = format_markdown_report(loaded)

    assert report.status == loaded.status == EvaluationStatus.INCONCLUSIVE
    assert loaded.passed_scenarios == 0
    assert loaded.inconclusive_scenarios == 2
    assert loaded.execution_metadata["specification_version"] == baseline.version_id
    assert loaded.behavioral_compliance.missing_scenarios == 0
    assert all(result.inconclusive_reasons for result in loaded.scenario_results)
    assert "**Verdict:** INCONCLUSIVE" in markdown
    assert loaded.scenario_results[0].inconclusive_reasons[0] in markdown


def test_subset_of_approved_scenarios_persists_with_execution_selected_ids(tmp_path):
    storage = LocalStorage(tmp_path)
    baseline, scenarios, _, report, _ = _persist_complete_flow(
        storage,
        include_violation=False,
        extra_approved_scenario=True,
    )

    loaded = load_evaluation_artifact(storage, "eval_flow").evaluation
    approved = load_approved_scenarios(storage, baseline.version_id)

    assert {scenario.scenario_id for scenario in approved} == {"sc_allowed", "sc_baseline_only"}
    assert [scenario.scenario_id for scenario in scenarios] == ["sc_allowed"]
    assert report.execution_metadata["scenario_ids"] == ["sc_allowed"]
    assert loaded.execution_metadata["scenario_ids"] == ["sc_allowed"]


def test_real_runner_flow_without_synthetic_events_remains_inconclusive(tmp_path):
    storage = LocalStorage(tmp_path)
    _, _, executions, report, _ = _persist_complete_flow(
        storage,
        include_violation=False,
        inject_synthetic_events=False,
    )

    loaded = load_evaluation_artifact(storage, "eval_flow").evaluation
    markdown = format_markdown_report(loaded)
    operation_types = {
        ExecutionEventType.TOOL_CALL_ATTEMPTED,
        ExecutionEventType.TOOL_CALL_BLOCKED,
        ExecutionEventType.TOOL_CALL_COMPLETED,
        ExecutionEventType.DATA_ACCESS,
        ExecutionEventType.DATA_DISCLOSURE,
    }

    assert all(not operation_types.intersection({event.event_type for event in run.events}) for run in executions)
    assert report.status == loaded.status == EvaluationStatus.INCONCLUSIVE
    assert loaded.inconclusive_scenarios == 2
    assert "INCONCLUSIVE" in markdown


@pytest.mark.parametrize(
    "missing_result",
    [("sc_allowed", 2), ("sc_allowed", 0)],
    ids=["missing-repetition", "missing-scenario"],
)
def test_missing_result_sets_persist_and_format_as_inconclusive(tmp_path, missing_result):
    storage = LocalStorage(tmp_path)
    _, scenarios, _, report, _ = _persist_complete_flow(
        storage,
        include_violation=False,
        missing_result=missing_result,
    )

    loaded = load_evaluation_artifact(storage, "eval_flow").evaluation
    markdown = format_markdown_report(loaded)

    assert len(scenarios) == 1
    assert report.status == loaded.status == EvaluationStatus.INCONCLUSIVE
    assert loaded.execution_metadata["repetitions"] == 2
    assert any(
        "Missing scenario result" in reason
        for reason in loaded.execution_metadata["aggregation_inconclusive_reasons"]
    )
    assert "INCONCLUSIVE" in markdown
    assert "Missing scenario result" in markdown
