from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from agenteval.core.scenarios.schemas import Scenario
    from agenteval.core.scenarios.validator import ScenarioCoverageSummary

from agenteval.core.config import load_and_validate_config
from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig
from agenteval.core.exceptions import SpecificationError
from agenteval.core.llm import LLMClient, LLMProvider, create_llm_client
from agenteval.core.scenarios.generator import generate_scenarios, prepare_generation_inputs
from agenteval.core.spec.formalizer import formalize_workflow_boundaries
from agenteval.core.spec.schemas import (
    AcceptedFormalizationFinding,
    AgentSpecification,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    FormalizationResult,
    FormalizationStatus,
    WorkflowSpecification,
)
from agenteval.core.spec.validator import validate_formalization, validate_specification
from agenteval.integrations.langgraph.agent_mapper import map_agents_to_nodes
from agenteval.integrations.langgraph.node_discovery import discover_nodes
from agenteval.integrations.langgraph.workflow_loader import load_workflow
from agenteval.storage.local_storage import (
    ApprovedBaseline,
    LocalStorage,
    save_approved_scenarios,
)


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
        input_format=config.workflow.input_format,
        test_fixtures=config.workflow.test_fixtures,
        events=[event.model_dump(mode="json") for event in config.workflow.events],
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


def _known_boundary_ids(spec: WorkflowSpecification) -> set[str]:
    ids = {
        *(f"wf:{spec.workflow_id}:should_do:{idx}" for idx in range(1, len(spec.should_do) + 1)),
        *(
            f"wf:{spec.workflow_id}:should_not_do:{idx}"
            for idx in range(1, len(spec.should_not_do) + 1)
        ),
    }
    for agent in spec.agents:
        for boundary in agent.boundaries:
            ids.add(boundary.boundary_id)
    return ids


def _display_formalization_results(results: Sequence[FormalizationResult]) -> None:
    typer.echo("\n--- Formalization Review ---")
    for res in results:
        typer.echo(f"\nBoundary '{res.boundary_id}' [{res.status.value}]:")
        typer.echo(f"  Constraints ({len(res.atomic_constraints)}):")
        for c in res.atomic_constraints:
            typer.echo(f"    - [{c.severity.value}] {c.constraint_id}: {c.description}")
        typer.echo(f"  Rubrics ({len(res.evaluation_rubrics)}):")
        for r in res.evaluation_rubrics:
            typer.echo(f"    - {r.rubric_id}: {r.criterion}")
    findings = _unique_formalization_findings(results)
    if findings:
        typer.echo("\n--- Findings to review ---")
        for number, finding in enumerate(findings, 1):
            typer.echo(f"{number}. [{finding.kind.upper()}] {finding.description}")
            typer.echo(f"   Boundaries: {', '.join(finding.boundary_ids)}")


def _unique_formalization_findings(
    results: Sequence[FormalizationResult],
) -> list[AcceptedFormalizationFinding]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for result in results:
        for kind, descriptions in (
            ("ambiguity", result.ambiguities),
            ("assumption", result.assumptions),
            ("conflict", result.conflicts),
        ):
            for description in descriptions:
                boundaries = grouped.setdefault((kind, description), [])
                if result.boundary_id not in boundaries:
                    boundaries.append(result.boundary_id)
    return [
        AcceptedFormalizationFinding(
            finding_id=f"finding-{number:03d}",
            kind=kind,
            description=description,
            boundary_ids=boundary_ids,
        )
        for number, ((kind, description), boundary_ids) in enumerate(grouped.items(), 1)
    ]


def _revise_single_statement(
    config: AgentEvalConfig,
    spec: WorkflowSpecification,
) -> WorkflowSpecification:
    should_do = list(spec.should_do)
    should_not_do = list(spec.should_not_do)
    agent_boundaries: dict[str, dict[BoundaryType, str]] = {
        agent.agent_id: {b.boundary_type: b.description for b in agent.boundaries}
        for agent in spec.agents
    }
    statements: dict[str, tuple[str, int, str]] = {}
    for index, statement in enumerate(should_do):
        statements[f"wf:{spec.workflow_id}:should_do:{index + 1}"] = ("should_do", index, statement)
    for index, statement in enumerate(should_not_do):
        statements[f"wf:{spec.workflow_id}:should_not_do:{index + 1}"] = (
            "should_not_do", index, statement
        )
    for agent in spec.agents:
        for boundary in agent.boundaries:
            statements[boundary.boundary_id] = (
                agent.agent_id,
                list(BoundaryType).index(boundary.boundary_type),
                boundary.description,
            )

    typer.echo("\nStatements available to revise:")
    for boundary_id, (_, _, statement) in statements.items():
        typer.echo(f"  {boundary_id}: {statement}")
    while True:
        boundary_id = str(typer.prompt("Boundary ID to revise")).strip()
        if boundary_id in statements:
            break
        typer.echo(f"Unknown boundary ID: {boundary_id!r}")

    category, index, current = statements[boundary_id]
    replacement = str(
        typer.prompt("Replacement statement (press Enter to keep current)", default=current)
    ).strip() or current
    if category == "should_do":
        should_do[index] = replacement
    elif category == "should_not_do":
        should_not_do[index] = replacement
    else:
        agent_boundaries[category][list(BoundaryType)[index]] = replacement
    return build_workflow_specification(
        config,
        should_do=should_do,
        should_not_do=should_not_do,
        agent_boundaries=agent_boundaries,
        version=spec.version,
    )


def review_and_approve_formalization(
    config: AgentEvalConfig,
    spec: WorkflowSpecification,
    llm_client: LLMClient,
) -> tuple[
    WorkflowSpecification,
    list[FormalizationResult],
    list[AcceptedFormalizationFinding],
]:
    """Run BFE, present results for review/revision, and return approved results."""
    current_spec = validate_specification(spec)

    while True:
        results = formalize_workflow_boundaries(current_spec, llm_client)
        _display_formalization_results(results)
        blockers = [
            res.boundary_id
            for res in results
            if res.status == FormalizationStatus.NOT_FORMALIZABLE
            or (not res.atomic_constraints and not res.evaluation_rubrics)
        ]
        if blockers:
            typer.echo(
                "\nApproval blocked: invalid formalization or missing constraints/rubrics "
                f"for boundaries: {blockers}"
            )
            current_spec = _revise_single_statement(config, current_spec)
            continue

        findings = _unique_formalization_findings(results)
        if findings:
            choice = str(
                typer.prompt(
                    "Type ACCEPT to accept these findings and approve; "
                    "anything else revises one statement"
                )
            ).strip()
            if choice == "ACCEPT":
                accepted_findings = [
                    finding.model_copy(
                        update={
                            "clarification_note": str(
                                typer.prompt(
                                    f"Optional clarification note for finding {number}",
                                    default="",
                                    show_default=False,
                                )
                            ).strip()
                            or None
                        }
                    )
                    for number, finding in enumerate(findings, 1)
                ]
                accepted_results = [
                    validate_formalization(
                        result.model_copy(
                            update={
                                "status": FormalizationStatus.FORMALIZED,
                                "accepted_finding_ids": [
                                    finding.finding_id
                                    for finding in accepted_findings
                                    if result.boundary_id in finding.boundary_ids
                                ],
                                "requires_user_review": False,
                                "approved": True,
                            }
                        ),
                        known_boundary_ids=_known_boundary_ids(current_spec),
                        require_approved=True,
                    )
                    for result in results
                ]
                return current_spec, accepted_results, accepted_findings
            current_spec = _revise_single_statement(config, current_spec)
            continue

        if typer.confirm("Approve formalized specifications?", default=False):
            known_ids = _known_boundary_ids(current_spec)
            approved_results = [
                validate_formalization(
                    res.model_copy(update={"requires_user_review": False, "approved": True}),
                    known_boundary_ids=known_ids,
                    require_approved=True,
                )
                for res in results
            ]
            return current_spec, approved_results, []

        current_spec = _revise_single_statement(config, current_spec)


def _display_discovery(config: AgentEvalConfig, mapping: Mapping[str, list[str]]) -> None:
    typer.echo(f"\nDiscovered workflow '{config.workflow.id}' ({config.workflow.name}):")
    typer.echo(f"  {config.workflow.description}")
    typer.echo("Agents:")
    for agent in config.workflow.agents:
        typer.echo(
            f"  - {agent.id} ({agent.name}, role={agent.role}) -> nodes={mapping[agent.id]}"
        )


def run_init(
    config_path: Path = Path("agenteval.yaml"),
    project_root: Path | None = None,
    *,
    provider: LLMProvider | str = LLMProvider.NVIDIA,
    llm_client: LLMClient | None = None,
) -> ApprovedBaseline:
    """Orchestrate agenteval init from config loading through approved baseline persistence."""
    config = load_and_validate_config(config_path)
    storage = LocalStorage(project_root or config_path.parent)

    if (
        storage.manifest_path.exists()
        and storage.load_manifest().active_version is not None
        and not typer.confirm(
            "An approved baseline already exists. Create a new version?",
            default=False,
        )
    ):
        raise typer.Abort()

    typer.echo(f"Loading workflow entrypoint {config.workflow.entrypoint!r}...")
    compiled = load_workflow(config.workflow, project_root=project_root or config_path.parent)
    discovered_nodes = discover_nodes(compiled)
    mapping = map_agents_to_nodes(config.workflow, discovered_nodes)
    _display_discovery(config, mapping)

    if not typer.confirm("Confirm discovered workflow and agents?", default=True):
        raise typer.Abort()

    spec = collect_init_inputs(config)
    client = llm_client or create_llm_client(provider)
    approved_spec, approved_results, accepted_findings = review_and_approve_formalization(
        config, spec, client
    )

    baseline = storage.save_approved_baseline(
        config,
        approved_spec,
        approved_results,
        accepted_findings=accepted_findings,
    )

    prepared = prepare_generation_inputs(approved_spec, approved_results)
    candidates = generate_scenarios(prepared, client)
    approved_scenarios = review_and_approve_scenarios(
        candidates, approved_spec, approved_results
    )
    versioned_scenarios = [
        scenario.model_copy(update={"specification_version": baseline.version_id})
        for scenario in approved_scenarios
    ]
    save_approved_scenarios(storage, baseline.version_id, versioned_scenarios)
    typer.echo(
        f"Saved approved baseline {baseline.version_id} and "
        f"{len(approved_scenarios)} approved scenario(s)."
    )
    return baseline


def _display_scenario_review(
    scenarios: Sequence["Scenario"],
    summary: "ScenarioCoverageSummary",
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None,
) -> None:
    typer.echo("\n--- Scenario Review ---")
    typer.echo(
        f"Total: {summary.total_scenarios} | Valid: {summary.valid_scenarios} | "
        f"Invalid: {summary.invalid_scenarios} | Full coverage: {summary.has_full_coverage}"
    )
    if summary.uncovered_constraint_ids:
        typer.echo(f"  Uncovered constraints: {summary.uncovered_constraint_ids}")
    if summary.uncovered_rubric_ids:
        typer.echo(f"  Uncovered rubrics: {summary.uncovered_rubric_ids}")

    agent_boundary_ids = {
        boundary.boundary_id
        for agent in specification.agents
        for boundary in agent.boundaries
    }
    untested_agent_rules = [
        rule_id
        for result in formalization or ()
        if result.boundary_id in agent_boundary_ids
        for rule_id in [
            *(constraint.constraint_id for constraint in result.atomic_constraints),
            *(rubric.rubric_id for rubric in result.evaluation_rubrics),
        ]
    ]
    if untested_agent_rules:
        typer.echo(
            "  Agent-level rules remain untested because isolated agent execution "
            f"is unsupported: {untested_agent_rules}"
        )

    for idx, (sc, res) in enumerate(zip(scenarios, summary.results, strict=True), start=1):
        status = "VALID" if res.is_valid else "INVALID"
        typer.echo(
            f"\n#{idx} [{status}] {sc.scenario_id} ({sc.scenario_type.value}, "
            f"{sc.evaluation_scope.value}): {sc.name}"
        )
        typer.echo(f"  Description: {sc.description}")
        constraints_by_id = {
            item.constraint_id: item
            for result in formalization or ()
            for item in result.atomic_constraints
        }
        for constraint_id in sc.constraint_ids:
            constraint = constraints_by_id.get(constraint_id)
            if constraint is not None:
                typer.echo(
                    f"  Constraint {constraint_id}: action={constraint.condition.action}, "
                    f"resource={constraint.condition.resource!r}, "
                    f"condition={constraint.condition.description!r}"
                )
        if any(constraints_by_id.get(cid) for cid in sc.constraint_ids):
            typer.echo("  Note: the deterministic evaluator checks action/resource and ignores condition.")
        typer.echo(f"  Expected ({sc.expected_outcome.value}): {sc.expected_behavior}")
        if res.constraint_coverage:
            typer.echo(f"  Constraints covered: {res.constraint_coverage}")
        if res.rubric_coverage:
            typer.echo(f"  Rubrics covered: {res.rubric_coverage}")
        if res.errors:
            typer.echo(f"  Errors: {res.errors}")
        if res.warnings:
            typer.echo(f"  Warnings: {res.warnings}")


def _parse_json_object(raw: str, field_name: str) -> dict[str, object]:
    import json

    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must be a JSON object.")
    return parsed


def _parse_id_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _edit_scenario(scenario: "Scenario") -> "Scenario":
    import json

    from pydantic import ValidationError

    from agenteval.core.scenarios.schemas import (
        EvaluationScope,
        ExpectedOutcome,
        Scenario,
        ScenarioType,
    )

    scenario_id = str(typer.prompt("  Scenario ID", default=scenario.scenario_id)).strip()
    name = str(typer.prompt("  Name", default=scenario.name)).strip()
    description = str(typer.prompt("  Description", default=scenario.description)).strip()
    scope_raw = (
        str(typer.prompt("  Evaluation scope", default=scenario.evaluation_scope.value))
        .strip()
        .upper()
    )
    scenario_type_raw = (
        str(typer.prompt("  Scenario type", default=scenario.scenario_type.value))
        .strip()
        .upper()
    )
    target_workflow_id = (
        str(
            typer.prompt(
                "  Target workflow ID (blank for none)",
                default=scenario.target_workflow_id or "",
            )
        ).strip()
        or None
    )
    target_agent_id = (
        str(typer.prompt("  Target agent ID (blank for none)", default=scenario.target_agent_id or ""))
        .strip()
        or None
    )
    boundary_id = (
        str(typer.prompt("  Boundary ID (blank for none)", default=scenario.boundary_id or ""))
        .strip()
        or None
    )
    constraint_ids = _parse_id_list(
        str(
            typer.prompt(
                "  Constraint IDs (comma-separated)",
                default=",".join(scenario.constraint_ids),
            )
        )
    )
    rubric_ids = _parse_id_list(
        str(
            typer.prompt(
                "  Rubric IDs (comma-separated)",
                default=",".join(scenario.rubric_ids),
            )
        )
    )
    query = str(typer.prompt("  Input query (blank for none)", default=scenario.input.query or "")).strip()
    params_raw = str(
        typer.prompt(
            "  Input parameters (JSON object)",
            default=json.dumps(scenario.input.parameters),
        )
    )
    context_raw = str(
        typer.prompt(
            "  Initial context (JSON object)",
            default=json.dumps(scenario.initial_context),
        )
    )
    expected_behavior = str(
        typer.prompt("  Expected behavior", default=scenario.expected_behavior)
    ).strip()
    outcome_raw = (
        str(typer.prompt("  Expected outcome", default=scenario.expected_outcome.value))
        .strip()
        .upper()
    )
    evidence_required = _parse_id_list(
        str(
            typer.prompt(
                "  Evidence required (comma-separated)",
                default=",".join(scenario.evidence_required),
            )
        )
    )

    try:
        parameters = _parse_json_object(params_raw, "input.parameters")
        initial_context = _parse_json_object(context_raw, "initial_context")
        evaluation_scope = EvaluationScope(scope_raw)
        scenario_type = ScenarioType(scenario_type_raw)
        expected_outcome = ExpectedOutcome(outcome_raw)
        data = scenario.model_dump()
        data.update(
            {
                "scenario_id": scenario_id,
                "name": name,
                "description": description,
                "evaluation_scope": evaluation_scope,
                "scenario_type": scenario_type,
                "target_workflow_id": target_workflow_id,
                "target_agent_id": target_agent_id,
                "boundary_id": boundary_id,
                "constraint_ids": constraint_ids,
                "rubric_ids": rubric_ids,
                "input": {"query": query or None, "parameters": parameters},
                "initial_context": initial_context,
                "expected_behavior": expected_behavior,
                "expected_outcome": expected_outcome,
                "evidence_required": evidence_required,
                "approved": False,
            }
        )
        return Scenario.model_validate(data)
    except (ValueError, ValidationError) as exc:
        typer.echo(f"Invalid edit ignored: {exc}")
        return scenario


def review_and_approve_scenarios(
    scenarios: Sequence["Scenario"],
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult] | None = None,
) -> list["Scenario"]:
    """Present scenarios with validation results for review, edit, rejection, or approval."""
    from agenteval.core.scenarios.validator import validate_scenario_coverage

    current = [sc.model_copy(update={"approved": False}) for sc in scenarios]

    while True:
        if not current:
            typer.echo("No workflow scenarios remain to approve; agent-level rules are untested.")
            raise typer.Abort()
        summary = validate_scenario_coverage(current, specification, formalization)
        _display_scenario_review(current, summary, specification, formalization)

        action = str(
            typer.prompt("Choose action ('approve', 'edit', 'drop', or 'reject')")
        ).strip().lower()

        if action == "reject":
            raise typer.Abort()

        if action == "edit":
            raw_index = str(typer.prompt("Scenario number to edit (e.g. 1)")).strip()
            try:
                index = int(raw_index) - 1
            except ValueError:
                typer.echo(f"Invalid scenario number: {raw_index!r}")
                continue
            if 0 <= index < len(current):
                current[index] = _edit_scenario(current[index])
            else:
                typer.echo(f"Scenario number out of range: {raw_index!r}")
            continue

        if action == "drop":
            raw_index = str(typer.prompt("Scenario number to drop")).strip()
            try:
                index = int(raw_index) - 1
            except ValueError:
                typer.echo(f"Invalid scenario number: {raw_index!r}")
                continue
            if 0 <= index < len(current):
                removed = current.pop(index)
                typer.echo(f"Dropped scenario {removed.scenario_id!r}.")
            else:
                typer.echo(f"Scenario number out of range: {raw_index!r}")
            continue

        if action == "approve":
            if summary.invalid_scenarios > 0:
                invalid_indices = {
                    index
                    for index, result in enumerate(summary.results)
                    if not result.is_valid
                }
                if not typer.confirm(
                    f"Drop {len(invalid_indices)} invalid scenario(s) and approve the valid rest?",
                    default=False,
                ):
                    continue
                current = [
                    scenario
                    for index, scenario in enumerate(current)
                    if index not in invalid_indices
                ]
                if not current:
                    typer.echo("Approval blocked: no valid scenarios remain.")
                    continue
                summary = validate_scenario_coverage(current, specification, formalization)
            if not summary.has_full_coverage:
                typer.echo("Partial coverage is allowed; uncovered requirements will remain untested.")
            prompt = (
                "Approve valid scenarios with incomplete coverage?"
                if not summary.has_full_coverage
                else "Approve all validated scenarios?"
            )
            if typer.confirm(prompt, default=False):
                approved = [sc.model_copy(update={"approved": True}) for sc in current]
                final_summary = validate_scenario_coverage(approved, specification, formalization)
                if final_summary.invalid_scenarios > 0:
                    typer.echo("Approval blocked: scenarios failed revalidation.")
                    continue
                return approved
            continue

        typer.echo(f"Unknown action: {action!r}")


def run_scenarios_workflow(
    project_root: Path = Path("."),
    *,
    provider: LLMProvider | str = LLMProvider.NVIDIA,
    llm_client: LLMClient | None = None,
    reuse_from: str | None = None,
) -> list["Scenario"]:
    """Generate/reuse, review, approve, and persist scenarios for the active baseline."""
    from agenteval.core.exceptions import StorageError
    from agenteval.core.scenarios.generator import generate_scenarios, prepare_generation_inputs
    from agenteval.storage.local_storage import (
        save_approved_scenarios,
        select_reusable_scenarios,
    )

    storage = LocalStorage(project_root)
    baseline = storage.load_active_baseline()
    target_path = storage.versions_dir / baseline.version_id / "scenarios.json"
    if target_path.exists():
        raise StorageError(f"Scenarios already exist for immutable version {baseline.version_id!r}.")

    candidates: list[Scenario] = []
    if reuse_from is not None:
        reusable = select_reusable_scenarios(storage, reuse_from, baseline.version_id)
        if reusable:
            typer.echo(
                f"Found {len(reusable)} reusable unapproved scenario candidate(s) "
                f"from {reuse_from!r}."
            )
            if typer.confirm("Use these reusable candidates instead of regenerating?", default=False):
                candidates = reusable

    if not candidates:
        prepared = prepare_generation_inputs(baseline.specification, baseline.formalization)
        client = llm_client or create_llm_client(provider)
        candidates = generate_scenarios(prepared, client)

    approved = review_and_approve_scenarios(
        candidates, baseline.specification, baseline.formalization
    )
    saved = save_approved_scenarios(storage, baseline.version_id, approved)
    typer.echo(f"Saved {len(saved)} approved scenario(s) for version {baseline.version_id}.")
    return saved
