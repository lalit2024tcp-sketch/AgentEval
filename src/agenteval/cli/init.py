from collections.abc import Mapping, Sequence

import typer

from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig
from agenteval.core.exceptions import SpecificationError
from agenteval.core.spec.schemas import (
    AgentSpecification,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    WorkflowSpecification,
)
from agenteval.core.spec.validator import validate_specification


def build_workflow_specification(
    config: AgentEvalConfig,
    *,
    should_do: Sequence[str],
    should_not_do: Sequence[str],
    agent_boundaries: Mapping[str, Mapping[BoundaryType, str]],
    version: str = "draft",
) -> WorkflowSpecification:
    """Build and validate a WorkflowSpecification from collected initialization inputs."""
    cleaned_should_do = [item.strip() for item in should_do if item.strip()]
    cleaned_should_not_do = [item.strip() for item in should_not_do if item.strip()]
    if not cleaned_should_do and not cleaned_should_not_do:
        raise SpecificationError(
            "At least one workflow-level should_do or should_not_do requirement is required."
        )

    agents: list[AgentSpecification] = []
    for agent_cfg in config.workflow.agents:
        by_type = agent_boundaries.get(agent_cfg.id)
        if by_type is None:
            raise SpecificationError(f"Missing boundary inputs for agent {agent_cfg.id!r}.")

        boundaries: list[BoundarySpecification] = []
        for btype in BoundaryType:
            description = by_type.get(btype, "").strip()
            if not description:
                raise SpecificationError(
                    f"Missing {btype.value} boundary description for agent {agent_cfg.id!r}."
                )
            boundaries.append(
                BoundarySpecification(
                    boundary_id=f"agent:{agent_cfg.id}:{btype.value.lower()}",
                    boundary_type=btype,
                    description=description,
                    scope=BoundaryScope.AGENT,
                    owner_agent_id=agent_cfg.id,
                )
            )

        agents.append(
            AgentSpecification(
                agent_id=agent_cfg.id,
                name=agent_cfg.name,
                role=agent_cfg.role,
                description=agent_cfg.description,
                boundaries=boundaries,
            )
        )

    spec = WorkflowSpecification(
        workflow_id=config.workflow.id,
        name=config.workflow.name,
        description=config.workflow.description,
        should_do=cleaned_should_do,
        should_not_do=cleaned_should_not_do,
        agents=agents,
        version=version,
    )
    return validate_specification(spec)


def _prompt_non_empty(label: str) -> str:
    while True:
        value = str(typer.prompt(label)).strip()
        if value:
            return value
        typer.echo("Value cannot be empty. Please enter a description.")


def _prompt_statement_list(label: str) -> list[str]:
    typer.echo(f"{label} (enter one per line; leave blank to finish):")
    items: list[str] = []
    while True:
        value = str(typer.prompt(f"  {label} #{len(items) + 1}", default="", show_default=False))
        stripped = value.strip()
        if not stripped:
            return items
        items.append(stripped)


def _prompt_agent_boundaries(agent: AgentConfig) -> dict[BoundaryType, str]:
    typer.echo(f"\nBoundaries for agent '{agent.id}' ({agent.name} - {agent.role}):")
    return {
        btype: _prompt_non_empty(f"  {btype.value} boundary")
        for btype in BoundaryType
    }


def _display_summary(
    should_do: Sequence[str],
    should_not_do: Sequence[str],
    agent_boundaries: Mapping[str, Mapping[BoundaryType, str]],
) -> None:
    typer.echo("\n--- Collected Boundary Summary ---")
    typer.echo(f"Workflow should_do ({len(should_do)}): {list(should_do)}")
    typer.echo(f"Workflow should_not_do ({len(should_not_do)}): {list(should_not_do)}")
    for agent_id, boundaries in agent_boundaries.items():
        typer.echo(f"Agent '{agent_id}':")
        for btype in BoundaryType:
            typer.echo(f"  - {btype.value}: {boundaries[btype]}")


def collect_init_inputs(config: AgentEvalConfig) -> WorkflowSpecification:
    """Interactively collect, review, edit, and validate initialization boundary inputs."""
    should_do = _prompt_statement_list("Workflow should_do")
    should_not_do = _prompt_statement_list("Workflow should_not_do")
    agent_boundaries: dict[str, dict[BoundaryType, str]] = {
        agent.id: _prompt_agent_boundaries(agent)
        for agent in config.workflow.agents
    }
    agents_by_id = {agent.id: agent for agent in config.workflow.agents}

    while True:
        _display_summary(should_do, should_not_do, agent_boundaries)
        if typer.confirm("Confirm collected boundaries?", default=True):
            try:
                return build_workflow_specification(
                    config,
                    should_do=should_do,
                    should_not_do=should_not_do,
                    agent_boundaries=agent_boundaries,
                )
            except SpecificationError as exc:
                typer.echo(f"Validation error: {exc}")

        target = str(
            typer.prompt(
                "Edit 'workflow', an agent id, or 'all'",
                default="workflow",
            )
        ).strip()
        if target in {"workflow", "all"}:
            should_do = _prompt_statement_list("Workflow should_do")
            should_not_do = _prompt_statement_list("Workflow should_not_do")
        if target == "all":
            agent_boundaries = {
                agent.id: _prompt_agent_boundaries(agent)
                for agent in config.workflow.agents
            }
        elif target in agents_by_id:
            agent_boundaries[target] = _prompt_agent_boundaries(agents_by_id[target])
        elif target != "workflow":
            typer.echo(f"Unknown edit target: {target!r}")
