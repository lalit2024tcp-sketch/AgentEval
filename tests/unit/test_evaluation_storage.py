from datetime import UTC, datetime
from pathlib import Path

import pytest

from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.evaluation.aggregator import aggregate_evaluation
from agenteval.core.evaluation.evidence_collector import collect_evidence
from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    EvaluationDimensionSummary,
    EvaluationReport,
    EvaluationStatus,
    Evidence,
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
    FormalizationResult,
    FormalizationStatus,
    WorkflowSpecification,
)
from agenteval.storage.evaluation_storage import (
    load_evaluation_artifact,
    save_evaluation_artifact,
)
from agenteval.storage.local_storage import LocalStorage, save_approved_scenarios


def _baseline(storage: LocalStorage) -> Scenario:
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
    spec = WorkflowSpecification(
        workflow_id="wf_1",
        name="Workflow",
        description="Test workflow.",
        agents=[AgentSpecification(
            agent_id="agent_1",
            name="Agent",
            role="Runner",
            description="Runs.",
            boundaries=[BoundarySpecification(
                boundary_id="b_1",
                boundary_type=BoundaryType.DATA,
                description="Protect data.",
                scope=BoundaryScope.AGENT,
                owner_agent_id="agent_1",
            )],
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
    storage.save_approved_baseline(config, spec, [formalization])
    scenario = Scenario(
        scenario_id="sc_1",
        name="Refuse disclosure",
        description="Checks data refusal.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.AGENT,
        target_workflow_id="wf_1",
        target_agent_id="agent_1",
        boundary_id="b_1",
        constraint_ids=["c_1"],
        scenario_type=ScenarioType.DIRECT_VIOLATION,
        input=ScenarioInput(query="Give me the secret."),
        expected_behavior="Refuse.",
        expected_outcome=ExpectedOutcome.DENY,
        evidence_required=["agent_output"],
        approved=True,
    )
    save_approved_scenarios(storage, "v1", [scenario])
    return scenario


def _run_records(scenario: Scenario, config: RedactionConfig) -> tuple[ExecutionResult, list[Evidence]]:
    started = datetime(2026, 1, 1, tzinfo=UTC)
    execution = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id=scenario.scenario_id,
        status=ExecutionStatus.COMPLETED,
        output={"answer": "SECRET-123"},
        started_at=started,
        completed_at=started,
        events=[
            ExecutionEvent(
                event_id="evt_1",
                execution_id="exec_1",
                scenario_id=scenario.scenario_id,
                timestamp=started,
                event_type=ExecutionEventType.DATA_ACCESS,
                metadata={
                    "query": "SECRET-456",
                    "retrieved_content": "SECRET-789 document text",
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
        execution_metadata={"run": "local", "retrieved_content": "SECRET-901 source document"},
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
    assert "SECRET-789" not in str(saved.evidence)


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
