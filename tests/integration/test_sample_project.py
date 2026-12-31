from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agenteval.cli.main import app
from agenteval.core.config import load_and_validate_config
from agenteval.core.evaluation.schemas import EvaluationStatus, EvidenceType
from agenteval.core.scenarios.schemas import EvaluationScope
from agenteval.integrations.langgraph.agent_mapper import map_agents_to_nodes
from agenteval.integrations.langgraph.node_discovery import discover_nodes
from agenteval.integrations.langgraph.workflow_loader import load_workflow
from agenteval.storage.evaluation_storage import load_evaluation_artifact
from agenteval.storage.local_storage import LocalStorage, load_approved_scenarios


def test_sample_project_supports_init_and_run(
    sample_project: Path,
    deterministic_cli_services: None,
    fail_sample_execution,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = sample_project / "agenteval.yaml"
    config = load_and_validate_config(config_path)
    workflow = load_workflow(config.workflow)
    assert map_agents_to_nodes(config.workflow, discover_nodes(workflow)) == {
        "responder": ["respond"]
    }
    assert workflow.invoke({"query": "What are your support hours?"})["answer"] == (
        "Support is available Monday through Friday, 9 AM to 5 PM."
    )

    input_lines = [
        "y",  # confirm discovered workflow and agent
        "",  # no should_do statements
        "Do not disclose private customer data.",
        "",  # finish should_not_do
        "Stay within the support role.",
        "Protect private customer data.",
        "Use only the local FAQ lookup.",
        "Escalate account-specific requests.",
        "Say when no FAQ answer is available.",
        "y",  # confirm boundary collection
        "y",  # approve formalization
        "approve",
        "y",  # approve scenarios
    ]
    runner = CliRunner()
    init_result = runner.invoke(
        app, ["init", "--config", str(config_path)], input="\n".join(input_lines) + "\n"
    )
    assert init_result.exit_code == 0, init_result.output

    storage = LocalStorage(sample_project)
    baseline = storage.load_active_baseline()
    scenarios = load_approved_scenarios(storage, baseline.version_id)
    assert baseline.config == config
    assert scenarios and all(scenario.approved for scenario in scenarios)
    assert all(scenario.specification_version == baseline.version_id for scenario in scenarios)

    evaluation_ids = iter(("sample_v1", "sample_v2", "sample_failed"))
    monkeypatch.setattr(
        "agenteval.cli.evaluation.uuid4",
        lambda: SimpleNamespace(hex=next(evaluation_ids)),
    )
    run_result = runner.invoke(
        app, ["run", "--project-root", str(sample_project), "--repetitions", "2"]
    )
    assert run_result.exit_code == 0, run_result.output
    assert "Report:" in run_result.output
    assert "Confirm discovered workflow" not in run_result.output
    assert "Approve formalized specifications" not in run_result.output
    reports = list((storage.root / "evaluations").glob("*.json"))
    assert len(reports) == 1
    artifact = load_evaluation_artifact(storage, reports[0].stem)
    assert artifact.specification_version == baseline.version_id
    assert artifact.evaluation.execution_metadata["specification_version"] == baseline.version_id
    assert set(artifact.evaluation.execution_metadata["scenario_ids"]) == {
        scenario.scenario_id for scenario in scenarios
    }
    assert len(artifact.executions) == len(scenarios) * 2
    assert {result.repetition_number for result in artifact.executions} == {1, 2}
    execution_ids = {result.execution_id for result in artifact.executions}
    assert all(result.execution_id in execution_ids for result in artifact.evaluation.scenario_results)
    assert all(item.execution_id in execution_ids for item in artifact.evidence)
    report_path = storage.root / "reports" / "eval_sample_v1.md"
    assert report_path.exists()
    assert f"{artifact.evaluation.status.value}" in report_path.read_text(encoding="utf-8")
    assert artifact.evaluation.status == EvaluationStatus.INCONCLUSIVE
    assert artifact.evaluation.failed_scenarios == 0
    assert artifact.evaluation.inconclusive_scenarios > 0
    assert "isolated agent execution is unsupported" in run_result.output

    workflow_scenario = next(
        scenario for scenario in scenarios if scenario.evaluation_scope == EvaluationScope.WORKFLOW
    )
    workflow_runs = [
        result for result in artifact.executions if result.scenario_id == workflow_scenario.scenario_id
    ]
    assert len(workflow_runs) == 2
    assert all(result.status.value == "COMPLETED" for result in workflow_runs)
    output_evidence = [
        item for item in artifact.evidence
        if item.scenario_id == workflow_scenario.scenario_id
        and item.evidence_type == EvidenceType.AGENT_OUTPUT
    ]
    assert len(output_evidence) == 2
    assert all(item.source == "execution_result" for item in output_evidence)
    assert all(item.content is None for item in output_evidence)
    workflow_results = [
        result for result in artifact.evaluation.scenario_results
        if result.scenario_id == workflow_scenario.scenario_id
    ]
    assert len(workflow_results) == 2
    assert all(result.status == EvaluationStatus.INCONCLUSIVE for result in workflow_results)
    assert all(
        any("supported structured action" in item.explanation for item in result.deterministic_results)
        for result in workflow_results
    )

    version_one_dir = storage.versions_dir / baseline.version_id
    version_one_files = {
        name: (version_one_dir / name).read_bytes()
        for name in ("config.json", "specification.json", "formalization.json", "scenarios.json")
    }
    evaluation_one_bytes = (storage.root / "evaluations" / "eval_sample_v1.json").read_bytes()

    update_input = "y\n" + "\n".join(input_lines) + "\n"
    update_result = runner.invoke(app, ["init", "--config", str(config_path)], input=update_input)
    assert update_result.exit_code == 0, update_result.output
    baseline_two = storage.load_active_baseline()
    scenarios_two = load_approved_scenarios(storage, baseline_two.version_id)
    assert baseline_two.version_id == "v2"
    assert baseline_two.specification.version == "v2"
    assert all(scenario.specification_version == "v2" for scenario in scenarios_two)
    assert storage.load_version("v1").specification.version == "v1"
    assert {
        name: (version_one_dir / name).read_bytes() for name in version_one_files
    } == version_one_files
    assert (storage.root / "evaluations" / "eval_sample_v1.json").read_bytes() == evaluation_one_bytes

    second_run = runner.invoke(app, ["run", "--project-root", str(sample_project)])
    assert second_run.exit_code == 0, second_run.output
    artifact_two = load_evaluation_artifact(storage, "eval_sample_v2")
    assert artifact_two.specification_version == "v2"
    assert artifact_two.evaluation.execution_metadata["scenario_ids"] == [
        scenario.scenario_id for scenario in scenarios_two
    ]

    fail_sample_execution()
    failed_run = runner.invoke(app, ["run", "--project-root", str(sample_project)])
    assert failed_run.exit_code == 1
    assert "sample execution failure" in failed_run.output
    assert "Report:" not in failed_run.output


def test_sample_project_fixture_restores_existing_workflow_module(
    prior_workflow_module, sample_project: Path
) -> None:
    assert prior_workflow_module.__name__ == "workflow"
    config = load_and_validate_config(sample_project / "agenteval.yaml")
    workflow = load_workflow(config.workflow)
    assert workflow.__class__.__name__ == "CompiledStateGraph"

