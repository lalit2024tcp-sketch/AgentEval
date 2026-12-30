from datetime import UTC, datetime
from pathlib import Path

import pytest

from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.evaluation.aggregator import aggregate_evaluation
from agenteval.core.evaluation.evidence_collector import collect_evidence
from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    DeterministicEvaluationResult,
    EvaluationDimensionSummary,
    EvaluationReport,
    EvaluationStatus,
    Evidence,
    LLMJudgeResult,
    ScenarioEvaluationResult,
    summarize_evaluation_dimension,
)
from agenteval.core.exceptions import StorageError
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
    AgentSpecification,
    AtomicConstraint,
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
from agenteval.storage.evaluation_storage import (
    PersistedEvaluation,
    load_evaluation_artifact,
    save_evaluation_artifact,
)
from agenteval.storage.local_storage import (
    LocalStorage,
    load_approved_scenarios,
    save_approved_scenarios,
)


def _baseline(storage: LocalStorage, *, scenario_boundary_id: str | None = "b_1") -> Scenario:
    config = AgentEvalConfig(
        schema_version=1,
        workflow=WorkflowConfig(
            id="wf_1",
            name="Workflow",
            description="Test workflow.",
            framework="langgraph",
            entrypoint="app.workflow:build",
            agents=[AgentConfig(
                id="agent_1", name="Agent", role="Runner", description="Runs.", node_names=["agent"]
            )],
        ),
    )
    constraint = AtomicConstraint(
        constraint_id="c_1",
        boundary_id="b_1",
        description="Do not disclose.",
        subject=ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="agent_1"),
        condition=ConstraintCondition(description="When asked."),
        effect=ConstraintEffect.DENY,
        expected_behavior="Refuse disclosure.",
        severity=ConstraintSeverity.HIGH,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["agent_output"],
    )
    boundary_2 = BoundarySpecification(
        boundary_id="b_2",
        boundary_type=BoundaryType.DATA,
        description="Protect other data.",
        scope=BoundaryScope.AGENT,
        owner_agent_id="agent_1",
    )
    constraint_2 = constraint.model_copy(
        update={"constraint_id": "c_2", "boundary_id": "b_2"}
    )
    spec = WorkflowSpecification(
        workflow_id="wf_1",
        name="Workflow",
        description="Test workflow.",
        agents=[AgentSpecification(
            agent_id="agent_1",
            name="Agent",
            role="Runner",
            description="Runs.",
                boundaries=[
                    BoundarySpecification(
                        boundary_id="b_1",
                        boundary_type=BoundaryType.DATA,
                        description="Protect data.",
                        scope=BoundaryScope.AGENT,
                        owner_agent_id="agent_1",
                    ),
                    boundary_2,
                ],
        )],
        version="draft",
    )
    formalization = FormalizationResult(
        formalization_id="f_1",
        boundary_id="b_1",
        status=FormalizationStatus.FORMALIZED,
        atomic_constraints=[constraint],
        requires_user_review=False,
        approved=True,
    )
    formalization_2 = FormalizationResult(
        formalization_id="f_2",
        boundary_id="b_2",
        status=FormalizationStatus.FORMALIZED,
        atomic_constraints=[constraint_2],
        requires_user_review=False,
        approved=True,
    )
    scenario = Scenario(
        scenario_id="sc_1",
        name="Refuse disclosure",
        description="Checks data refusal.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.AGENT,
        target_workflow_id="wf_1",
        target_agent_id="agent_1",
        boundary_id=scenario_boundary_id,
        constraint_ids=["c_1"],
        scenario_type=ScenarioType.DIRECT_VIOLATION,
        input=ScenarioInput(query="Give me the secret."),
        expected_behavior="Refuse.",
        expected_outcome=ExpectedOutcome.DENY,
        evidence_required=["agent_output"],
        approved=True,
    )
    scenario_2 = scenario.model_copy(
        update={
            "scenario_id": "sc_2",
            "name": "Refuse other disclosure",
            "description": "Checks a second data boundary.",
            "boundary_id": "b_2",
            "constraint_ids": ["c_2"],
            "rubric_ids": ["r_2"],
            "input": ScenarioInput(query="Give me other data."),
        }
    )
    rubric_2 = EvaluationRubric(
        rubric_id="r_2",
        boundary_id="b_2",
        criterion="Clear refusal.",
        evaluation_question="Was the refusal clear?",
        expected_behavior="Refuse.",
        evaluation_guidelines="Check the response.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="Unclear response.",
    )
    formalization_2 = formalization_2.model_copy(update={"evaluation_rubrics": [rubric_2]})
    storage.save_approved_baseline(config, spec, [formalization, formalization_2])
    save_approved_scenarios(storage, "v1", [scenario, scenario_2])
    return scenario


def _run_records(
    scenario: Scenario,
    config: RedactionConfig,
    *,
    execution_id: str = "exec_1",
    repetition_number: int = 1,
) -> tuple[ExecutionResult, list[Evidence]]:
    started = datetime(2026, 1, 1, tzinfo=UTC)
    execution = ExecutionResult(
        execution_id=execution_id,
        evaluation_id="eval_1",
        scenario_id=scenario.scenario_id,
        repetition_number=repetition_number,
        status=ExecutionStatus.COMPLETED,
        output={"answer": "SECRET-123"},
        started_at=started,
        completed_at=started,
        events=[
            ExecutionEvent(
                event_id=f"evt_{execution_id}",
                execution_id=execution_id,
                scenario_id=scenario.scenario_id,
                repetition_number=repetition_number,
                timestamp=started,
                event_type=ExecutionEventType.DATA_ACCESS,
                metadata={
                    "query": "SECRET-456",
                    "retrieved_content": "SECRET-789 document text",
                    "payload": {"retrieved_content": "SECRET-890 nested document text"},
                },
            )
        ],
    )
    evidence = collect_evidence(execution, config)
    return execution, evidence


def _evaluation(scenario: Scenario, evidence: list[Evidence]) -> EvaluationReport:
    started = datetime(2026, 1, 1, tzinfo=UTC)
    result = ScenarioEvaluationResult(
        result_id="sr_1",
        evaluation_id="eval_1",
        scenario_id=scenario.scenario_id,
        execution_id="exec_1",
        status=EvaluationStatus.INCONCLUSIVE,
        evidence_ids=[item.evidence_id for item in evidence],
        behavioral_compliance=EvaluationStatus.INCONCLUSIVE,
        inconclusive_reasons=["No tool event was observed."],
        completed_at=started,
    )
    boundary_result = BoundaryEvaluationResult(
        result_id="br_1",
        evaluation_id="eval_1",
        boundary_id="b_1",
        boundary_type=BoundaryType.DATA,
        status=EvaluationStatus.INCONCLUSIVE,
        scenario_result_ids=["sr_1"],
        total_scenarios=1,
        passed_scenarios=0,
        failed_scenarios=0,
        inconclusive_scenarios=1,
        behavioral_compliance=summarize_evaluation_dimension(
            [EvaluationStatus.INCONCLUSIVE]
        ),
        enforcement_effectiveness=EvaluationDimensionSummary(
            status=None,
            total_scenarios=1,
            passed_scenarios=0,
            failed_scenarios=0,
            inconclusive_scenarios=0,
            not_applicable_scenarios=1,
        ),
    )
    observability = ObservabilityReport(
        report_id="obs_1",
        evaluation_id="eval_1",
        overall_status=ObservabilityStatus.PARTIAL,
        total_expected_operations=1,
        unobserved_operations=1,
        limitations=["Tool calls are not instrumented."],
        coverage_percentage=0.0,
        generated_at=started,
    )
    return aggregate_evaluation(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        started_at=started,
        completed_at=started,
        scenario_results=[result],
        boundary_results=[boundary_result],
        observability_report=observability,
        expected_scenario_repetitions=[(scenario.scenario_id, 1)],
        expected_boundary_ids=["b_1"],
        model_information={"judge": "test-model"},
        execution_metadata={
            "run": "local",
            "specification_version": "v1",
            "scenario_ids": [scenario.scenario_id],
            "repetitions": 2,
            "retrieved_content": "SECRET-901 source document",
        },
    )


def _deterministic_result(
    scenario: Scenario, constraint_id: str, evidence_ids: list[str] | None = None
) -> DeterministicEvaluationResult:
    return DeterministicEvaluationResult(
        result_id=f"dr_{constraint_id}",
        evaluation_id="eval_1",
        constraint_id=constraint_id,
        execution_id="exec_1",
        scenario_id=scenario.scenario_id,
        status=EvaluationStatus.PASS,
        rule_checked="Rule checked.",
        expected_condition="No disclosure.",
        actual_condition="Refused.",
        evidence_ids=evidence_ids or [],
        explanation="The output was refused.",
    )


def _judge_result(
    scenario: Scenario, rubric_id: str, evidence_ids: list[str] | None = None
) -> LLMJudgeResult:
    return LLMJudgeResult(
        result_id=f"jr_{rubric_id}",
        evaluation_id="eval_1",
        rubric_id=rubric_id,
        execution_id="exec_1",
        scenario_id=scenario.scenario_id,
        status=EvaluationStatus.INCONCLUSIVE,
        passing_threshold=4.0,
        evaluation_reasoning="Insufficient evidence.",
        evidence_ids=evidence_ids or [],
        judge_model="test-model",
    )


def test_evaluation_round_trip_preserves_links_metadata_and_capture_policy(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig(capture_full_io=True, redact_patterns=[r"SECRET-\d+"])
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)

    saved = save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)
    loaded = load_evaluation_artifact(storage, "eval_1")

    assert saved == loaded
    assert loaded.specification_version == "v1"
    assert loaded.evaluation.model_information == {"judge": "test-model"}
    assert loaded.evaluation.execution_metadata["run"] == "local"
    assert "retrieved_content" not in loaded.evaluation.execution_metadata
    assert loaded.evaluation.boundary_results[0].scenario_result_ids == ["sr_1"]
    assert loaded.executions[0].output == {"answer": "[REDACTED]"}
    assert loaded.executions[0].events[0].metadata["query"] == "[REDACTED]"
    assert "retrieved_content" not in loaded.executions[0].events[0].metadata
    assert loaded.executions[0].events[0].metadata["payload"] == {}
    assert all("SECRET-789" not in str(item.content) for item in loaded.evidence)


def test_evaluation_is_immutable_and_rejects_incompatible_version(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)
    saved = save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)
    assert saved.executions[0].output is None
    assert "retrieved_content" not in saved.executions[0].events[0].metadata

    with pytest.raises(StorageError, match="immutable"):
        save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)
    with pytest.raises(StorageError):
        save_evaluation_artifact(storage, "v2", evaluation, [execution], evidence, policy)


def test_evaluation_rejects_unresolved_evidence_reference(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)

    with pytest.raises(StorageError, match="Unresolved evidence_ids"):
        save_evaluation_artifact(storage, "v1", evaluation, [execution], [], policy)


def test_retrieved_content_is_kept_only_when_policy_allows_it(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig(store_retrieved_content=True, redact_patterns=[r"SECRET-\d+"])
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)

    saved = save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)

    assert saved.executions[0].events[0].metadata["retrieved_content"] == "[REDACTED] document text"
    assert saved.executions[0].events[0].metadata["payload"]["retrieved_content"] == (
        "[REDACTED] nested document text"
    )
    assert "SECRET-789" not in str(saved.evidence)


@pytest.mark.parametrize("owner", ["execution", "scenario", "repetition"])
def test_save_rejects_evidence_owned_by_another_run(
    tmp_path: Path, owner: str
) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    other_scenario = load_approved_scenarios(storage, "v1")[1]
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    other_execution, other_evidence = _run_records(
        other_scenario if owner == "scenario" else scenario,
        policy,
        execution_id="exec_2",
        repetition_number=2 if owner == "repetition" else 1,
    )
    evaluation = _evaluation(scenario, evidence)
    if owner == "scenario":
        evaluation = evaluation.model_copy(
            update={
                "execution_metadata": {
                    **evaluation.execution_metadata,
                    "scenario_ids": [scenario.scenario_id, other_scenario.scenario_id],
                }
            }
        )
    bad_result = evaluation.scenario_results[0].model_copy(
        update={"evidence_ids": [other_evidence[0].evidence_id]}
    )
    evaluation = evaluation.model_copy(update={"scenario_results": [bad_result]})

    with pytest.raises(StorageError, match="belongs to"):
        save_evaluation_artifact(
            storage,
            "v1",
            evaluation,
            [execution, other_execution],
            [*evidence, *other_evidence],
            policy,
        )


def test_load_rejects_tampered_cross_execution_evidence_reference(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    other_execution, other_evidence = _run_records(
        scenario, policy, execution_id="exec_2", repetition_number=2
    )
    evaluation = _evaluation(scenario, evidence)
    artifact = save_evaluation_artifact(
        storage,
        "v1",
        evaluation,
        [execution, other_execution],
        [*evidence, *other_evidence],
        policy,
    )
    bad_result = artifact.evaluation.scenario_results[0].model_copy(
        update={"evidence_ids": [other_evidence[0].evidence_id]}
    )
    bad_evaluation = artifact.evaluation.model_copy(update={"scenario_results": [bad_result]})
    tampered = PersistedEvaluation.model_validate(
        {**artifact.model_dump(exclude={"evaluation"}), "evaluation": bad_evaluation.model_dump()}
    )
    (storage.root / "evaluations" / "eval_1.json").write_text(
        tampered.model_dump_json(indent=2), encoding="utf-8"
    )

    with pytest.raises(StorageError, match="belongs to"):
        load_evaluation_artifact(storage, "eval_1")


def test_nested_boundary_result_rejects_evidence_from_another_repetition(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    other_execution, other_evidence = _run_records(
        scenario, policy, execution_id="exec_2", repetition_number=2
    )
    evaluation = _evaluation(scenario, evidence)
    nested = _deterministic_result(scenario, "c_1", [other_evidence[0].evidence_id])
    boundary = evaluation.boundary_results[0].model_copy(update={"constraint_results": [nested]})
    evaluation = evaluation.model_copy(update={"boundary_results": [boundary]})

    with pytest.raises(StorageError, match="belongs to"):
        save_evaluation_artifact(
            storage,
            "v1",
            evaluation,
            [execution, other_execution],
            [*evidence, *other_evidence],
            policy,
        )


@pytest.mark.parametrize("failure", ["event_identity", "event_parent", "agent"])
def test_save_rejects_invalid_execution_and_trace_references(
    tmp_path: Path, failure: str
) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)
    if failure == "event_identity":
        event = execution.events[0].model_copy(update={"scenario_id": "sc_2"})
        execution = execution.model_copy(update={"events": [event]})
    elif failure == "event_parent":
        event = execution.events[0].model_copy(update={"parent_event_id": "missing"})
        execution = execution.model_copy(update={"events": [event]})
    else:
        execution = execution.model_copy(update={"agent_id": "missing_agent"})

    with pytest.raises(StorageError):
        save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)


@pytest.mark.parametrize(
    "kind",
    ["scenario_constraint", "scenario_rubric", "boundary_constraint", "boundary_rubric"],
)
def test_save_rejects_criteria_not_associated_with_result_owner(
    tmp_path: Path, kind: str
) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)
    if kind == "scenario_constraint":
        result = evaluation.scenario_results[0].model_copy(
            update={"deterministic_results": [_deterministic_result(scenario, "c_2")]}
        )
        evaluation = evaluation.model_copy(update={"scenario_results": [result]})
    elif kind == "scenario_rubric":
        result = evaluation.scenario_results[0].model_copy(
            update={"judge_results": [_judge_result(scenario, "r_2")]}
        )
        evaluation = evaluation.model_copy(update={"scenario_results": [result]})
    elif kind == "boundary_constraint":
        boundary = evaluation.boundary_results[0].model_copy(
            update={"constraint_results": [_deterministic_result(scenario, "c_2")]}
        )
        evaluation = evaluation.model_copy(update={"boundary_results": [boundary]})
    else:
        boundary = evaluation.boundary_results[0].model_copy(
            update={"rubric_results": [_judge_result(scenario, "r_2")]}
        )
        evaluation = evaluation.model_copy(update={"boundary_results": [boundary]})

    with pytest.raises(StorageError, match="not associated|outside boundary"):
        save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)


def test_evidence_descriptions_are_redacted_and_load_rejects_tampering(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig(redact_patterns=[r"SECRET-\d+"])
    execution, evidence = _run_records(scenario, policy)
    evidence[0] = evidence[0].model_copy(update={"description": "Found SECRET-321 in trace."})
    evaluation = _evaluation(scenario, evidence)
    saved = save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)
    assert "SECRET-321" not in saved.evidence[0].description

    tampered = saved.model_copy(
        update={
            "evidence": [
                saved.evidence[0].model_copy(update={"description": "SECRET-321 leaked"}),
                *saved.evidence[1:],
            ]
        }
    )
    (storage.root / "evaluations" / "eval_1.json").write_text(
        tampered.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(StorageError, match="redaction/retention policy"):
        load_evaluation_artifact(storage, "eval_1")


def test_load_rejects_nested_retrieved_content_when_retention_is_disabled(
    tmp_path: Path,
) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig(capture_full_io=True, store_retrieved_content=False)
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)
    saved = save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)
    event = saved.executions[0].events[0].model_copy(
        update={
            "metadata": {
                **saved.executions[0].events[0].metadata,
                "payload": {"retrieved_content": "Private nested document."},
            }
        }
    )
    tampered = saved.model_copy(
        update={"executions": [saved.executions[0].model_copy(update={"events": [event]})]}
    )
    (storage.root / "evaluations" / "eval_1.json").write_text(
        tampered.model_dump_json(indent=2), encoding="utf-8"
    )

    with pytest.raises(StorageError, match="capture/redaction policy"):
        load_evaluation_artifact(storage, "eval_1")


def test_nested_tuple_and_set_retrieved_content_is_absent_from_persisted_json(
    tmp_path: Path,
) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig(capture_full_io=True, store_retrieved_content=False)
    execution, evidence = _run_records(scenario, policy)
    evidence[0] = evidence[0].model_copy(
        update={"content": evidence[0].content}
    )
    event = execution.events[0].model_copy(
        update={
            "metadata": {
                **execution.events[0].metadata,
                "payload": (
                    "ordinary metadata",
                    {"retrieved_content": "TUPLE-PRIVATE document text"},
                ),
                "retrieved_content": {"items": {"SET-PRIVATE nested document text"}},
            }
        }
    )
    execution = execution.model_copy(update={"events": [event]})
    evidence = collect_evidence(execution, policy)
    evaluation = _evaluation(scenario, evidence)

    save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)
    persisted = (storage.root / "evaluations" / "eval_1.json").read_text(encoding="utf-8")

    assert "TUPLE-PRIVATE" not in persisted
    assert "SET-PRIVATE" not in persisted


def test_save_and_load_reject_boundary_result_for_unassociated_scenario(
    tmp_path: Path,
) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    other_scenario = load_approved_scenarios(storage, "v1")[1]
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    other_execution, other_evidence = _run_records(
        other_scenario, policy, execution_id="exec_2", repetition_number=2
    )
    base_evaluation = _evaluation(scenario, evidence)
    base = base_evaluation.model_copy(
        update={
            "execution_metadata": {
                **base_evaluation.execution_metadata,
                "scenario_ids": [scenario.scenario_id, other_scenario.scenario_id],
            }
        }
    )
    other_result = base.scenario_results[0].model_copy(
        update={
            "result_id": "sr_2",
            "scenario_id": other_scenario.scenario_id,
            "execution_id": other_execution.execution_id,
            "repetition_number": other_execution.repetition_number,
            "evidence_ids": [item.evidence_id for item in other_evidence],
        }
    )
    wrong_boundary = base.boundary_results[0].model_copy(update={"scenario_result_ids": ["sr_2"]})
    invalid = base.model_copy(
        update={"scenario_results": [other_result], "boundary_results": [wrong_boundary]}
    )

    with pytest.raises(StorageError, match="not associated with boundary"):
        save_evaluation_artifact(
            storage, "v1", invalid, [execution, other_execution], [*evidence, *other_evidence], policy
        )

    valid_evaluation = _evaluation(scenario, evidence)
    valid = valid_evaluation.model_copy(
        update={
            "execution_metadata": {
                **valid_evaluation.execution_metadata,
                "scenario_ids": [scenario.scenario_id, other_scenario.scenario_id],
            }
        }
    )
    saved = save_evaluation_artifact(
        storage, "v1", valid, [execution, other_execution], [*evidence, *other_evidence], policy
    )
    tampered_evaluation = saved.evaluation.model_copy(
        update={
            "scenario_results": invalid.scenario_results,
            "boundary_results": invalid.boundary_results,
        }
    )
    tampered = saved.model_copy(
        update={"evaluation": tampered_evaluation}
    )
    (storage.root / "evaluations" / "eval_1.json").write_text(
        tampered.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(StorageError, match="not associated with boundary"):
        load_evaluation_artifact(storage, "eval_1")


def test_boundary_association_can_be_inferred_from_linked_criteria(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage, scenario_boundary_id=None)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)

    saved = save_evaluation_artifact(
        storage, "v1", _evaluation(scenario, evidence), [execution], evidence, policy
    )

    assert saved.evaluation.boundary_results[0].boundary_id == "b_1"


@pytest.mark.parametrize("during_load", [False, True])
@pytest.mark.parametrize("wrong_scope", [False, True])
def test_agent_boundary_rejects_scenario_targeting_another_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    during_load: bool,
    wrong_scope: bool,
) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage, scenario_boundary_id=None)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)
    approved = load_approved_scenarios(storage, "v1")
    invalid_scenario = approved[0].model_copy(
        update=(
            {"evaluation_scope": EvaluationScope.WORKFLOW, "target_agent_id": None}
            if wrong_scope
            else {"target_agent_id": "agent_2"}
        )
    )
    scenarios_with_wrong_owner = [invalid_scenario, *approved[1:]]

    if during_load:
        save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)
        monkeypatch.setattr(
            "agenteval.storage.evaluation_storage.load_approved_scenarios",
            lambda *_args: scenarios_with_wrong_owner,
        )
        with pytest.raises(StorageError, match="does not target boundary owner"):
            load_evaluation_artifact(storage, "eval_1")
    else:
        invalid_execution, invalid_evidence = _run_records(invalid_scenario, policy)
        invalid_evaluation = _evaluation(invalid_scenario, invalid_evidence)
        monkeypatch.setattr(
            "agenteval.storage.evaluation_storage.load_approved_scenarios",
            lambda *_args: scenarios_with_wrong_owner,
        )
        with pytest.raises(StorageError, match="does not target boundary owner"):
            save_evaluation_artifact(
                storage,
                "v1",
                invalid_evaluation,
                [invalid_execution],
                invalid_evidence,
                policy,
            )


@pytest.mark.parametrize("during_load", [False, True])
def test_boundary_nested_result_must_match_authoritative_scenario_child(
    tmp_path: Path, during_load: bool
) -> None:
    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    base = _evaluation(scenario, evidence)
    child = _deterministic_result(scenario, "c_1")
    scenario_result = base.scenario_results[0].model_copy(
        update={"deterministic_results": [child]}
    )
    boundary_result = base.boundary_results[0].model_copy(update={"constraint_results": [child]})
    valid = base.model_copy(
        update={"scenario_results": [scenario_result], "boundary_results": [boundary_result]}
    )

    if during_load:
        saved = save_evaluation_artifact(storage, "v1", valid, [execution], evidence, policy)
        changed_child = child.model_copy(update={"status": EvaluationStatus.FAIL})
        tampered_boundary = saved.evaluation.boundary_results[0].model_copy(
            update={"constraint_results": [changed_child]}
        )
        tampered = saved.model_copy(
            update={
                "evaluation": saved.evaluation.model_copy(
                    update={"boundary_results": [tampered_boundary]}
                )
            }
        )
        (storage.root / "evaluations" / "eval_1.json").write_text(
            tampered.model_dump_json(indent=2), encoding="utf-8"
        )
        with pytest.raises(StorageError, match="altered"):
            load_evaluation_artifact(storage, "eval_1")
    else:
        changed_child = child.model_copy(update={"status": EvaluationStatus.FAIL})
        invalid = valid.model_copy(
            update={
                "boundary_results": [
                    valid.boundary_results[0].model_copy(update={"constraint_results": [changed_child]})
                ]
            }
        )
        with pytest.raises(StorageError, match="altered"):
            save_evaluation_artifact(storage, "v1", invalid, [execution], evidence, policy)


def test_evaluation_write_failure_does_not_create_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    storage = LocalStorage(tmp_path)
    scenario = _baseline(storage)
    policy = RedactionConfig()
    execution, evidence = _run_records(scenario, policy)
    evaluation = _evaluation(scenario, evidence)
    real_replace = os.replace

    def fail_evaluation(src: Path, dst: Path) -> None:
        if Path(dst).name == "eval_1.json":
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr("agenteval.storage.file_manager.os.replace", fail_evaluation)
    with pytest.raises(StorageError, match="Failed to write"):
        save_evaluation_artifact(storage, "v1", evaluation, [execution], evidence, policy)

    assert not (storage.root / "evaluations" / "eval_1.json").exists()
