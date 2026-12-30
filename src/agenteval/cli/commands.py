from collections.abc import Callable
from pathlib import Path

import typer

from agenteval.cli.init import run_init, run_scenarios_workflow
from agenteval.core.exceptions import AgentEvalError
from agenteval.core.llm import LLMProvider
from agenteval.storage.local_storage import LocalStorage


def _execute[T](operation: Callable[[], T]) -> T | None:
    """Run a module operation and translate domain failures into a CLI failure."""
    try:
        return operation()
    except AgentEvalError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def init_command(
    config: Path = typer.Option(
        Path("agenteval.yaml"),
        "--config",
        "-c",
        help="Path to agenteval.yaml configuration file.",
    ),
    provider: LLMProvider = typer.Option(
        LLMProvider.GROQ,
        "--provider",
        "-p",
        help="LLM provider to use for boundary formalization.",
    ),
) -> None:
    """Initialize or update project evaluation setup."""
    _execute(lambda: run_init(config_path=config, provider=provider))


def run_command(
    project_root: Path = typer.Option(
        Path("."),
        "--project-root",
        "-r",
        help="Project root directory containing the agenteval/ baseline.",
    ),
) -> None:
    """Run an evaluation using the approved local setup."""
    baseline = _execute(lambda: LocalStorage(project_root).load_active_baseline())
    if baseline is None:  # The operation either returns a baseline or exits on a domain error.
        raise typer.Exit(code=1)

    typer.echo(
        f"Loaded approved baseline {baseline.version_id} "
        f"for workflow '{baseline.specification.workflow_id}'."
    )
    typer.echo("Scenario execution is not implemented yet.")


def scenarios_command(
    project_root: Path = typer.Option(
        Path("."),
        "--project-root",
        "-r",
        help="Project root directory containing the agenteval/ baseline.",
    ),
    provider: LLMProvider = typer.Option(
        LLMProvider.GROQ,
        "--provider",
        "-p",
        help="LLM provider to use for scenario generation.",
    ),
    reuse_from: str | None = typer.Option(
        None,
        "--reuse-from",
        help="Optional prior specification version ID to reuse eligible scenarios from.",
    ),
) -> None:
    """Generate, review, approve, and persist scenarios for the active baseline."""
    _execute(
        lambda: run_scenarios_workflow(
            project_root=project_root,
            provider=provider,
            reuse_from=reuse_from,
        )
    )
