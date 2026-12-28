import typer

from agenteval.cli.commands import init_command, run_command
from agenteval.core.logging import configure_logging

app = typer.Typer(
    name="agenteval",
    help="Local-first, scenario-driven reliability evaluation for LangGraph workflows.",
    no_args_is_help=True,
)

app.command(name="init", help="Initialize or update project evaluation setup.")(init_command)
app.command(name="run", help="Run an evaluation using the approved local setup.")(run_command)


def main() -> None:
    """CLI entry point."""
    configure_logging()
    app()
