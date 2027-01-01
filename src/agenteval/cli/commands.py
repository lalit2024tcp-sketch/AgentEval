from collections.abc import Callable
from pathlib import Path

import typer

from agenteval.cli.evaluation import run_evaluation
from agenteval.cli.init import run_init, run_scenarios_workflow
from agenteval.core.exceptions import AgentEvalError
from agenteval.core.llm import LLMProvider


def _execute[T](operation: Callable[[], T]) -> T:
    """Run a module operation and translate domain failures into a CLI failure."""
    try:
        return operation()
    except typer.Abort as exc:
        typer.echo("Operation cancelled. No success was reported.", err=True)
        raise typer.Exit(code=1) from exc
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
        LLMProvider.NVIDIA,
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
    repetitions: int = typer.Option(1, "--repetitions", min=1),
    provider: LLMProvider = typer.Option(LLMProvider.NVIDIA, "--provider", "-p"),
    config: Path | None = typer.Option(None, "--config", "-c"),
    capture_full_io: bool = typer.Option(
        False,
        "--capture-full-io",
        help=(
            "Capture workflow input and output for rubric evaluation. Redaction remains enabled "
            "for known secrets; emails and phone numbers are not automatically redacted."
        ),
    ),
) -> None:
    """Run an evaluation using the approved local setup."""
    _execute(
        lambda: run_evaluation(
            project_root, repetitions, provider, config, capture_full_io=capture_full_io
        )
    )


def scenarios_command(
    project_root: Path = typer.Option(
        Path("."),
        "--project-root",
        "-r",
        help="Project root directory containing the agenteval/ baseline.",
    ),
    provider: LLMProvider = typer.Option(
        LLMProvider.NVIDIA,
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
