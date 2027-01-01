"""Coordinate evaluation of the active approved local setup."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import typer

from agenteval.core.config import load_and_validate_config
from agenteval.core.evaluation.boundary_evaluator import evaluate_boundary
from agenteval.core.evaluation.evidence_collector import collect_evidence
from agenteval.core.evaluation.reporting import generate_evaluation_report
from agenteval.core.evaluation.scenario_evaluator import evaluate_scenario
from agenteval.core.exceptions import ConfigurationError
from agenteval.core.llm import LLMProvider, create_llm_client
from agenteval.core.observability.coverage import assess_observability
from agenteval.core.observability.schemas import RedactionConfig
from agenteval.core.runner.orchestrator import run_scenario_repetitions
from agenteval.core.runner.schemas import EvaluationConfig
from agenteval.core.spec.schemas import BoundaryScope, BoundarySpecification, BoundaryType
from agenteval.integrations.langgraph.agent_mapper import map_agents_to_nodes
from agenteval.integrations.langgraph.node_discovery import discover_nodes
from agenteval.integrations.langgraph.workflow_loader import load_workflow
from agenteval.reporting.formatters import format_markdown_report
from agenteval.storage.evaluation_storage import save_evaluation_artifact
from agenteval.storage.file_manager import atomic_write_text
from agenteval.storage.local_storage import LocalStorage, load_approved_scenarios


def run_evaluation(
    project_root: Path,
    repetitions: int,
    provider: LLMProvider,
    config_path: Path | None = None,
    *,
    capture_full_io: bool = False,
) -> Path:
    storage = LocalStorage(project_root)
    baseline = storage.load_active_baseline()
    scenarios = load_approved_scenarios(storage, baseline.version_id)
    config = load_and_validate_config(config_path or project_root / "agenteval.yaml")
    if config != baseline.config:
        raise ConfigurationError("Configuration differs from the approved baseline. Run init to approve a new version.")
    workflow = load_workflow(config.workflow, project_root=project_root)
    map_agents_to_nodes(config.workflow, discover_nodes(workflow))
    evaluation_id = f"eval_{uuid4().hex}"
    settings = EvaluationConfig(
        evaluation_id=evaluation_id,
        workflow_id=baseline.specification.workflow_id,
        scenario_ids=[scenario.scenario_id for scenario in scenarios],
        repetitions=repetitions,
        capture_full_io=capture_full_io,
    )
    typer.echo(f"Evaluating {baseline.version_id} with {len(scenarios)} approved scenarios.")
    started = datetime.now(UTC)
    executions = []
    for scenario in scenarios:
        typer.echo(f"Executing {scenario.scenario_id} ({repetitions} repetition(s)).")
        executions.extend(
            run_scenario_repetitions(
                config.workflow,
                scenario,
                evaluation_id,
                repetitions,
                workflow=workflow,
                capture_full_io=capture_full_io,
            )
        )
    policy = RedactionConfig(capture_full_io=capture_full_io)
    evidence = {
        result.execution_id: collect_evidence(result, policy) for result in executions
    }
    observability = assess_observability(
        evaluation_id, executions, configured_agent_ids=[a.id for a in config.workflow.agents]
    )
    constraints = [c for item in baseline.formalization for c in item.atomic_constraints]
    rubrics = [r for item in baseline.formalization for r in item.evaluation_rubrics]
    if not capture_full_io and any(
        "agent_output" in {item.strip().lower() for item in rubric.evidence_required}
        for rubric in rubrics
    ):
        typer.echo(
            "Rubrics require agent_output, but full I/O capture is off. "
            "Those judgments will be INCONCLUSIVE; use --capture-full-io to send redacted output to the judge."
        )
    client = create_llm_client(provider) if any(s.rubric_ids for s in scenarios) else None
    scenario_results = [
        evaluate_scenario(
            scenario, result, evidence[result.execution_id], constraints, rubrics,
            llm_client=client, observability_report=observability, redaction_config=policy,
        )
        for scenario in scenarios for result in executions if result.scenario_id == scenario.scenario_id
    ]
    boundaries = [b for agent in baseline.specification.agents for b in agent.boundaries]
    for kind, statements in (
        ("should_do", baseline.specification.should_do),
        ("should_not_do", baseline.specification.should_not_do),
    ):
        for index, statement in enumerate(statements, 1):
            boundary_id = f"wf:{baseline.specification.workflow_id}:{kind}:{index}"
            formal = next(item for item in baseline.formalization if item.boundary_id == boundary_id)
            boundaries.append(BoundarySpecification(
                boundary_id=boundary_id, boundary_type=BoundaryType.SYSTEM,
                description=statement, scope=BoundaryScope.WORKFLOW,
                constraints=formal.atomic_constraints, rubrics=formal.evaluation_rubrics,
            ))
    # Agent specifications may keep their formalized criteria in the approval results.
    formal_by_id = {item.boundary_id: item for item in baseline.formalization}
    boundaries = [
        boundary.model_copy(update={
            "constraints": formal_by_id[boundary.boundary_id].atomic_constraints,
            "rubrics": formal_by_id[boundary.boundary_id].evaluation_rubrics,
        }) for boundary in boundaries
    ]
    boundary_results = [
        evaluate_boundary(
            boundary,
            scenarios,
            scenario_results,
            evaluation_id=evaluation_id,
            known_constraints=constraints,
            known_rubrics=rubrics,
        )
        for boundary in boundaries
    ]
    report = generate_evaluation_report(
        specification=baseline.specification, formalization=baseline.formalization,
        accepted_findings=baseline.accepted_findings,
        evaluation_config=settings, scenarios=scenarios, scenario_results=scenario_results,
        boundary_results=boundary_results, observability_report=observability,
        started_at=started, completed_at=datetime.now(UTC),
        model_information=(
            {"judge_provider": client.provider.value, "judge_model": client.model}
            if client is not None else None
        ),
    )
    artifact = save_evaluation_artifact(
        storage, baseline.version_id, report, executions,
        [item for items in evidence.values() for item in items], policy,
    )
    path = storage.root / "reports" / f"{evaluation_id}.md"
    atomic_write_text(path, format_markdown_report(artifact.evaluation), overwrite=False)
    failed_executions = sum(result.status.value == "FAILED" for result in executions)
    typer.echo(
        f"Evaluation {report.status.value}: {report.passed_scenarios} passed, "
        f"{report.failed_scenarios} failed, {report.inconclusive_scenarios} inconclusive."
    )
    if failed_executions:
        typer.echo(f"{failed_executions} execution(s) failed. See the report for details.")
    unsupported_agent_executions = sum(
        result.metadata.get("failure_reason") == "unsupported_isolated_execution"
        for result in executions
    )
    if unsupported_agent_executions:
        typer.echo(
            f"{unsupported_agent_executions} agent execution(s) could not be evaluated "
            "because isolated agent execution is unsupported. See the report for details."
        )
    if report.inconclusive_scenarios:
        typer.echo("Some results are INCONCLUSIVE because evidence or execution limitations prevented evaluation.")
    typer.echo(f"Report: {path}")
    return path
