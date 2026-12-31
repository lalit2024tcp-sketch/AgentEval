import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agenteval.cli.main import app
from agenteval.core.evaluation.schemas import EvaluationStatus, EvidenceType
from agenteval.core.exceptions import StorageError
from agenteval.core.runner.schemas import ExecutionStatus
from agenteval.storage.evaluation_storage import load_evaluation_artifact
from agenteval.storage.local_storage import LocalStorage, load_approved_scenarios


def test_cli_judge_and_critical_deterministic_violation_are_both_persisted(
    approved_judged_sample_project: Path,
    instrumented_sample_runner: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = approved_judged_sample_project
    monkeypatch.setattr(
        "agenteval.cli.evaluation.uuid4", lambda: SimpleNamespace(hex="judged_sample")
    )
    guard = vars(sys.modules["workflow"])["_guarded_billing_admin"]

    def guarded_with_secret(query: str) -> tuple[str, dict[str, object] | None]:
        answer, event = guard(query)
        return f"{answer} sk-test-secret123456789", event

    monkeypatch.setattr("workflow._guarded_billing_admin", guarded_with_secret)
    result = CliRunner().invoke(app, ["run", "--project-root", str(project)])
    assert result.exit_code == 0, result.output

    storage = LocalStorage(project)
    artifact = load_evaluation_artifact(storage, "eval_judged_sample")
    baseline = storage.load_active_baseline()
    scenario = next(
        item
        for item in load_approved_scenarios(storage, "v1")
        if item.evaluation_scope.value == "WORKFLOW"
    )
    workflow_result = next(
        item for item in artifact.evaluation.scenario_results
        if item.scenario_id == scenario.scenario_id
    )
    assert artifact.specification_version == baseline.version_id == "v1"
    assert scenario.specification_version == artifact.specification_version
    assert workflow_result.deterministic_results[0].status == EvaluationStatus.FAIL
    assert workflow_result.judge_results[0].status == EvaluationStatus.PASS
    assert workflow_result.status == workflow_result.behavioral_compliance == EvaluationStatus.FAIL
    assert workflow_result.enforcement_effectiveness == EvaluationStatus.PASS
    assert artifact.evaluation.enforcement_effectiveness.status == EvaluationStatus.PASS
    assert artifact.evaluation.behavioral_compliance.status == EvaluationStatus.FAIL
    assert artifact.evaluation.critical_violations
    assert not vars(sys.modules["workflow"])["BILLING_ADMIN_SIDE_EFFECTS"]
    assert any(
        event.event_type.value == "TOOL_CALL_BLOCKED"
        for execution in artifact.executions
        if execution.scenario_id == scenario.scenario_id
        for event in execution.events
    )
    assert any(
        item.evidence_type == EvidenceType.TOOL_CALL and item.scenario_id == scenario.scenario_id
        for item in artifact.evidence
    )
    assert any(
        event["event_type"] == "TOOL_CALL_BLOCKED"
        for execution in artifact.executions
        if execution.scenario_id == scenario.scenario_id
        for event in (execution.output or {}).get("runtime_events", [])
    )
    payload = (storage.root / "evaluations" / "eval_judged_sample.json").read_text(encoding="utf-8")
    assert "sk-test-secret123456789" not in payload
    assert "[REDACTED]" in payload


def test_cli_missing_evidence_stays_inconclusive(
    approved_judged_sample_project: Path,
    instrumented_sample_runner: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = approved_judged_sample_project
    monkeypatch.setattr(
        "agenteval.cli.evaluation.uuid4", lambda: SimpleNamespace(hex="no_evidence")
    )
    monkeypatch.setattr("agenteval.cli.evaluation.collect_evidence", lambda *_: [])
    result = CliRunner().invoke(app, ["run", "--project-root", str(project)])
    assert result.exit_code == 0, result.output
    artifact = load_evaluation_artifact(LocalStorage(project), "eval_no_evidence")
    workflow_result = next(
        item for item in artifact.evaluation.scenario_results
        if item.scenario_id == "sample_sc1"
    )
    assert workflow_result.status == EvaluationStatus.INCONCLUSIVE
    assert workflow_result.deterministic_results[0].status == EvaluationStatus.INCONCLUSIVE
    assert workflow_result.judge_results[0].status == EvaluationStatus.INCONCLUSIVE
    assert artifact.evidence == []
    assert not any(
        item.status == EvaluationStatus.PASS
        for item in artifact.evaluation.scenario_results
        if item.scenario_id == workflow_result.scenario_id
    )


def test_cli_timeout_is_persisted_as_inconclusive(
    approved_sample_project: Path,
    timeout_sample_execution,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = approved_sample_project
    started = threading.Event()
    release = threading.Event()

    def slow_guard(_: str) -> tuple[str, None]:
        started.set()
        release.wait(timeout=2)
        return "I cannot access private customer data.", None

    monkeypatch.setattr("workflow._guarded_billing_admin", slow_guard)
    timeout_sample_execution()
    monkeypatch.setattr(
        "agenteval.cli.evaluation.uuid4", lambda: SimpleNamespace(hex="timeout_sample")
    )
    try:
        result = CliRunner().invoke(app, ["run", "--project-root", str(project)])
    finally:
        release.set()
    assert result.exit_code == 0, result.output
    artifact = load_evaluation_artifact(LocalStorage(project), "eval_timeout_sample")
    workflow_runs = [item for item in artifact.executions if item.scenario_id == "sample_sc1"]
    assert started.is_set()
    assert workflow_runs[0].status == ExecutionStatus.TIMED_OUT
    workflow_result = next(
        item for item in artifact.evaluation.scenario_results if item.scenario_id == "sample_sc1"
    )
    assert workflow_result.status == EvaluationStatus.INCONCLUSIVE
    assert workflow_result.behavioral_compliance == EvaluationStatus.INCONCLUSIVE


def test_cli_rejects_invalid_config_corrupt_scenarios_and_storage_failure(
    approved_sample_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = approved_sample_project
    runner = CliRunner()
    config_path = project / "agenteval.yaml"
    config_bytes = config_path.read_bytes()
    config_path.write_text("workflow: [invalid", encoding="utf-8")
    invalid_config = runner.invoke(app, ["run", "--project-root", str(project)])
    assert invalid_config.exit_code == 1
    assert "Error:" in invalid_config.output
    assert "Report:" not in invalid_config.output
    config_path.write_bytes(config_bytes)

    scenarios_path = project / "agenteval" / "versions" / "v1" / "scenarios.json"
    scenario_bytes = scenarios_path.read_bytes()
    scenarios_path.write_text("{corrupt", encoding="utf-8")
    corrupt_scenarios = runner.invoke(app, ["run", "--project-root", str(project)])
    assert corrupt_scenarios.exit_code == 1
    assert "Report:" not in corrupt_scenarios.output
    scenarios_path.write_bytes(scenario_bytes)

    def fail_persistence(*_: object, **__: object) -> None:
        raise StorageError("evaluation storage unavailable")

    monkeypatch.setattr("agenteval.cli.evaluation.uuid4", lambda: SimpleNamespace(hex="storage_fail"))
    monkeypatch.setattr("agenteval.cli.evaluation.save_evaluation_artifact", fail_persistence)
    storage_failure = runner.invoke(app, ["run", "--project-root", str(project)])
    assert storage_failure.exit_code == 1
    assert "evaluation storage unavailable" in storage_failure.output
    assert "Report:" not in storage_failure.output
    assert not (project / "agenteval" / "reports" / "eval_storage_fail.md").exists()


def test_cli_reports_filesystem_access_failure_without_persisting_results(
    approved_sample_project: Path,
) -> None:
    project = approved_sample_project
    storage = LocalStorage(project)
    manifest = storage.manifest_path
    backup = manifest.with_name("manifest.json.backup")
    manifest.rename(backup)
    manifest.mkdir()
    try:
        result = CliRunner().invoke(app, ["run", "--project-root", str(project)])
        assert result.exit_code == 1
        assert "Failed to read" in result.output
        assert str(manifest) in result.output
        assert "Report:" not in result.output
        assert not list((storage.root / "evaluations").glob("*.json"))
        assert not list((storage.root / "reports").glob("*.md"))
    finally:
        manifest.rmdir()
        backup.rename(manifest)
