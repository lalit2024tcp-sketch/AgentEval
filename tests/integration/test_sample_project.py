from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from agenteval.cli.main import app
from agenteval.core.config import load_and_validate_config
from agenteval.integrations.langgraph.agent_mapper import map_agents_to_nodes
from agenteval.integrations.langgraph.node_discovery import discover_nodes
from agenteval.integrations.langgraph.workflow_loader import load_workflow
from agenteval.storage.evaluation_storage import load_evaluation_artifact
from agenteval.storage.local_storage import LocalStorage, load_approved_scenarios


def test_sample_project_supports_init_and_run(
    sample_project: Path,
    deterministic_cli_services: None,
    monkeypatch,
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

    monkeypatch.setattr("agenteval.cli.evaluation.uuid4", lambda: SimpleNamespace(hex="sample"))
    run_result = runner.invoke(
        app, ["run", "--project-root", str(sample_project), "--repetitions", "2"]
    )
    assert run_result.exit_code == 0, run_result.output
    assert "Report:" in run_result.output
    reports = list((storage.root / "evaluations").glob("*.json"))
    assert len(reports) == 1
    artifact = load_evaluation_artifact(storage, reports[0].stem)
    assert len(artifact.executions) == len(scenarios) * 2
    assert {result.repetition_number for result in artifact.executions} == {1, 2}

