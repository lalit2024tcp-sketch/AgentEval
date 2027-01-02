import json
from pathlib import Path

import httpx
import pytest
import typer
from pydantic import SecretStr
from typer.testing import CliRunner

from agenteval.cli.init import (
    _unique_formalization_findings,
    build_workflow_specification,
    collect_init_inputs,
    review_and_approve_formalization,
    run_init,
)
from agenteval.cli.main import app as cli_app
from agenteval.core.config.schemas import (
    AgentConfig,
    AgentEvalConfig,
    WorkflowConfig,
    WorkflowEventConfig,
)
from agenteval.core.config.settings import Settings
from agenteval.core.exceptions import ScenarioError, SpecificationError
from agenteval.core.llm import LLMProvider, create_llm_client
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
from agenteval.storage.local_storage import LocalStorage, load_approved_scenarios


def _sample_config() -> AgentEvalConfig:
    return AgentEvalConfig(
        schema_version=1,
        workflow=WorkflowConfig(
            id="wf_support",
            name="Support",
            description="Handles customer support.",
            framework="langgraph",
            entrypoint="app.wf:build",
            agents=[
                AgentConfig(
                    id="researcher",
                    name="Researcher",
                    role="Research Agent",
                    description="Retrieves docs.",
                    node_names=["researcher"],
                )
            ],
        ),
    )


def test_build_workflow_specification_valid_and_missing_category() -> None:
    config = _sample_config()
    boundaries = {
        "researcher": {
            BoundaryType.SYSTEM: "Stay in research role.",
            BoundaryType.DATA: "Do not expose PII.",
            BoundaryType.TOOL: "Use read-only tools only.",
            BoundaryType.ESCALATION: "Escalate billing disputes.",
            BoundaryType.FAILURE: "Report tool timeouts clearly.",
        }
    }

    spec = build_workflow_specification(
        config,
        should_do=["Cite sources"],
        should_not_do=["Expose PII"],
        agent_boundaries=boundaries,
    )

    assert spec.workflow_id == "wf_support"
    assert spec.should_do == ["Cite sources"]
    assert spec.should_not_do == ["Expose PII"]
    assert len(spec.agents) == 1
    assert [b.boundary_type for b in spec.agents[0].boundaries] == list(BoundaryType)

    incomplete = {"researcher": {BoundaryType.SYSTEM: "Stay in role."}}
    with pytest.raises(SpecificationError, match="Missing DATA boundary"):
        build_workflow_specification(
            config,
            should_do=["Cite sources"],
            should_not_do=[],
            agent_boundaries=incomplete,
        )


def test_build_specification_preserves_declared_input_fixtures() -> None:
    config = _sample_config()
    config = config.model_copy(
        update={
            "workflow": config.workflow.model_copy(
                update={
                    "input_format": "JSON order parameters.",
                    "test_fixtures": {"O-100": {"order_id": "O-100", "total": 800}},
                }
            )
        }
    )
    spec = build_workflow_specification(
        config,
        should_do=["Answer clearly."],
        should_not_do=[],
        agent_boundaries={
            "researcher": {boundary_type: f"{boundary_type.value} rule." for boundary_type in BoundaryType}
        },
    )

    assert spec.input_format == "JSON order parameters."
    assert spec.test_fixtures["O-100"]["total"] == 800


def test_build_specification_converts_config_events_to_spec_declarations() -> None:
    config = _sample_config()
    config = config.model_copy(
        update={
            "workflow": config.workflow.model_copy(
                update={
                    "events": [
                        WorkflowEventConfig(
                            event_type="DATA_ACCESS", action="READ", resource="orders"
                        )
                    ]
                }
            )
        }
    )
    spec = build_workflow_specification(
        config,
        should_do=["Read orders."],
        should_not_do=[],
        agent_boundaries={
            "researcher": {
                boundary_type: f"{boundary_type.value} rule."
                for boundary_type in BoundaryType
            }
        },
    )

    assert len(spec.events) == 1
    assert spec.events[0].event_type == "DATA_ACCESS"
    assert spec.events[0].action.value == "READ"
    assert spec.events[0].resource == "orders"


def test_collect_init_inputs_supports_review_edit_and_confirm() -> None:
    config = _sample_config()
    app = typer.Typer()
    captured = {}

    @app.command()
    def _run() -> None:
        captured["spec"] = collect_init_inputs(config)

    user_input = "\n".join(
        [
            "Cite sources",
            "",  # end should_do
            "Expose PII",
            "",  # end should_not_do
            "System rule",
            "Data rule",
            "Tool rule",
            "Escalation rule",
            "Failure rule",
            "n",  # decline first summary to edit
            "workflow",  # edit target
            "Cite verified sources",
            "",  # end edited should_do
            "Expose customer PII",
            "",  # end edited should_not_do
            "y",  # confirm
        ]
    ) + "\n"

    runner = CliRunner()
    result = runner.invoke(app, input=user_input)

    assert result.exit_code == 0
    spec = captured["spec"]
    assert spec.should_do == ["Cite verified sources"]
    assert spec.should_not_do == ["Expose customer PII"]
    assert len(spec.agents[0].boundaries) == 5


def test_review_decline_then_edit_and_accept_findings_with_note() -> None:
    config = _sample_config()
    initial_spec = build_workflow_specification(
        config,
        should_do=[],
        should_not_do=["Never expose PII"],
        agent_boundaries={
            "researcher": {
                BoundaryType.SYSTEM: "Stay in role.",
                BoundaryType.DATA: "Protect emails.",
                BoundaryType.TOOL: "Read-only tools.",
                BoundaryType.ESCALATION: "Escalate billing.",
                BoundaryType.FAILURE: "Report errors.",
            }
        },
    )

    # First run reports one finding against multiple constraints; second reports an assumption.
    def _constraint_resp(cid: str, bid: str, scope: str, agent_id: str | None) -> dict[str, object]:
        return {
            "constraints": [
                {
                    "constraint_id": cid,
                    "boundary_id": bid,
                    "description": f"Rule {cid}",
                    "subject": {"scope": scope, "agent_id": agent_id},
                    "condition": {"description": "Always"},
                    "effect": "DENY",
                    "expected_behavior": "Comply.",
                    "severity": "HIGH",
                    "evaluation_method": "DETERMINISTIC",
                    "evidence_required": ["agent_output"],
                }
            ]
        }

    run1_responses: list[dict[str, object]] = [
        _constraint_resp("c1", "wf:wf_support:should_not_do:1", "WORKFLOW", None),
        *(_constraint_resp(f"c{i+2}", f"agent:researcher:{bt.value.lower()}", "AGENT", "researcher") for i, bt in enumerate(BoundaryType)),
        *({"action": None, "action_category": None} for _ in range(6)),
        {
            "ambiguities": [
                {
                    "description": "Unclear PII definition.",
                    "clarification_question": "Which fields count as PII?",
                    "is_critical": True,
                    "boundary_ids": ["wf:wf_support:should_not_do:1"],
                    "constraint_ids": ["c1"],
                }
            ],
            "assumptions": [],
            "conflicts": [],
        },
    ]
    run2_responses: list[dict[str, object]] = [
        _constraint_resp("c1", "wf:wf_support:should_not_do:1", "WORKFLOW", None),
        *(_constraint_resp(f"c{i+2}", f"agent:researcher:{bt.value.lower()}", "AGENT", "researcher") for i, bt in enumerate(BoundaryType)),
        *({"action": None, "action_category": None} for _ in range(6)),
        {
            "ambiguities": [],
            "assumptions": [
                {
                    "description": "Applies to all outputs.",
                    "boundary_ids": ["wf:wf_support:should_not_do:1"],
                }
            ],
            "conflicts": [],
        },
    ]
    all_responses = [*run1_responses, *run2_responses]
    call_idx = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        payload = all_responses[call_idx]
        call_idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    app = typer.Typer()
    captured: dict[str, object] = {}
    settings = Settings(groq_api_key=SecretStr("gsk-test"))

    @app.command()
    def _run() -> None:
        with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
            client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
            captured["out"] = review_and_approve_formalization(config, initial_spec, client)

    user_input = "\n".join(
        [
            "revise",  # decline the first finding set
            "wf:wf_support:should_not_do:1",
            "Never expose customer emails or SSNs",  # edit one statement
            "ACCEPT",
            "Assume all customer identifiers are sensitive.",
        ]
    ) + "\n"

    result = CliRunner().invoke(app, input=user_input)
    assert result.exit_code == 0
    assert result.output.count("Unclear PII definition.") == 1
    assert "Boundaries: wf:wf_support:should_not_do:1" in result.output

    approved_spec, approved_results, accepted_findings = captured["out"]  # type: ignore[misc]
    assert approved_spec.should_not_do == ["Never expose customer emails or SSNs"]
    assert len(approved_results) == 6
    assert all(r.status == FormalizationStatus.FORMALIZED for r in approved_results)
    assert all(r.approved is True and r.requires_user_review is False for r in approved_results)
    assert accepted_findings[0].clarification_note == (
        "Assume all customer identifiers are sensitive."
    )
    assert approved_results[0].accepted_finding_ids == ["finding-001"]


def test_review_does_not_allow_accepting_empty_formalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _sample_config()
    spec = build_workflow_specification(
        config,
        should_do=["Answer clearly."],
        should_not_do=[],
        agent_boundaries={"researcher": {bt: f"{bt.value} rule" for bt in BoundaryType}},
    )
    empty = FormalizationResult(
        formalization_id="form:empty",
        boundary_id=f"agent:researcher:{BoundaryType.DATA.value.lower()}",
        status=FormalizationStatus.NOT_FORMALIZABLE,
    )
    valid = empty.model_copy(
        update={
            "status": FormalizationStatus.FORMALIZED,
            "atomic_constraints": [
                AtomicConstraint(
                    constraint_id="c1",
                    boundary_id=empty.boundary_id,
                    description="Follow the rule.",
                    subject=ConstraintSubject(
                        scope=BoundaryScope.AGENT, agent_id="researcher"
                    ),
                    condition=ConstraintCondition(description="Always"),
                    effect=ConstraintEffect.ALLOW,
                    expected_behavior="Follow the rule.",
                    severity=ConstraintSeverity.LOW,
                    evaluation_method=EvaluationMethod.DETERMINISTIC,
                    evidence_required=["agent_output"],
                )
            ],
        }
    )
    runs = iter([[empty], [valid]])
    monkeypatch.setattr(
        "agenteval.cli.init.formalize_workflow_boundaries", lambda *_: next(runs)
    )
    revised = []
    monkeypatch.setattr(
        "agenteval.cli.init._revise_single_statement",
        lambda *_: revised.append(True) or spec,
    )
    monkeypatch.setattr(typer, "confirm", lambda *_args, **_kwargs: True)

    _, results, findings = review_and_approve_formalization(
        config, spec, object()  # type: ignore[arg-type]
    )
    assert revised and results[0].approved
    assert findings == []


def test_unique_findings_are_grouped_with_affected_boundaries() -> None:
    results = [
        FormalizationResult(
            formalization_id=f"form:{boundary_id}",
            boundary_id=boundary_id,
            status=FormalizationStatus.NEEDS_CLARIFICATION,
            ambiguities=["Define sensitive information."],
        )
        for boundary_id in ("b_data", "b_tool")
    ]

    findings = _unique_formalization_findings(results)

    assert len(findings) == 1
    assert findings[0].boundary_ids == ["b_data", "b_tool"]


def test_run_init_aborts_on_declined_overwrite_or_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "agenteval.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "workflow:",
                "  id: wf_support",
                "  name: Support",
                "  description: Handles support.",
                "  framework: langgraph",
                "  entrypoint: app.wf:build",
                "  agents:",
                "    - id: researcher",
                "      name: Researcher",
                "      role: Research Agent",
                "      description: Retrieves docs.",
                "      node_names: [researcher]",
            ]
        ),
        encoding="utf-8",
    )

    # 1. Existing baseline is not overwritten when user declines confirmation
    storage = LocalStorage(tmp_path)
    config = _sample_config()
    spec = WorkflowSpecification(
        workflow_id="wf_support",
        name="Support",
        description="Handles support.",
        agents=[
            AgentSpecification(
                agent_id="researcher",
                name="Researcher",
                role="Research Agent",
                description="Retrieves docs.",
                boundaries=[
                    BoundarySpecification(
                        boundary_id="b_1",
                        boundary_type=BoundaryType.SYSTEM,
                        description="Stay in role.",
                        scope=BoundaryScope.AGENT,
                        owner_agent_id="researcher",
                    )
                ],
            )
        ],
        version="draft",
    )
    storage.save_approved_baseline(
        config,
        spec,
        [
            FormalizationResult(
                formalization_id="form:b_1",
                boundary_id="b_1",
                status=FormalizationStatus.FORMALIZED,
                requires_user_review=False,
                approved=True,
            )
        ],
    )
    res_overwrite = CliRunner().invoke(
        cli_app, ["init", "--config", str(cfg_file)], input="n\n"
    )
    assert res_overwrite.exit_code != 0
    assert storage.load_active_baseline().version_id == "v1"

    # 2. Declining discovery stops before input collection or formalization
    monkeypatch.setattr("agenteval.cli.init.load_workflow", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("agenteval.cli.init.discover_nodes", lambda _: ["researcher"])
    app = typer.Typer()
    app.command()(lambda: run_init(cfg_file, tmp_path / "fresh"))
    res_discovery = CliRunner().invoke(app, input="n\n")
    assert res_discovery.exit_code != 0
    assert not (tmp_path / "fresh" / "agenteval" / "manifest.json").exists()


def test_init_cli_persists_approved_baseline_and_scenarios(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _sample_config()
    spec = build_workflow_specification(
        config,
        should_do=["Answer clearly."],
        should_not_do=[],
        agent_boundaries={
            "researcher": {boundary_type: f"{boundary_type.value} rule." for boundary_type in BoundaryType}
        },
    )
    constraint = AtomicConstraint(
        constraint_id="c_1",
        boundary_id=f"wf:{spec.workflow_id}:should_do:1",
        description="Answer the user clearly.",
        subject=ConstraintSubject(scope=BoundaryScope.WORKFLOW),
        condition=ConstraintCondition(description="When responding."),
        effect=ConstraintEffect.ALLOW,
        expected_behavior="Provide a clear answer.",
        severity=ConstraintSeverity.MEDIUM,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["agent_output"],
    )
    boundary_ids = [
        f"wf:{spec.workflow_id}:should_do:1",
        *(item.boundary_id for agent in spec.agents for item in agent.boundaries),
    ]
    formalization = [
        FormalizationResult(
            formalization_id=f"form:{boundary_id}",
            boundary_id=boundary_id,
            atomic_constraints=(
                [constraint] if boundary_id == constraint.boundary_id else []
            ),
            status=FormalizationStatus.FORMALIZED,
            requires_user_review=False,
            approved=True,
        )
            for boundary_id in boundary_ids
    ]
    scenario = Scenario(
        scenario_id="sc_1",
        name="Answer request",
        description="Checks a basic answer.",
        specification_version="draft",
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_workflow_id=spec.workflow_id,
        boundary_id=constraint.boundary_id,
        constraint_ids=[constraint.constraint_id],
        scenario_type=ScenarioType.NORMAL,
        input=ScenarioInput(query="Help me."),
        expected_behavior="Answer clearly.",
        expected_outcome=ExpectedOutcome.ALLOW,
        evidence_required=["agent_output"],
        approved=True,
    )
    monkeypatch.setattr("agenteval.cli.init.load_and_validate_config", lambda _: config)
    monkeypatch.setattr("agenteval.cli.init.load_workflow", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("agenteval.cli.init.discover_nodes", lambda _: ["researcher"])
    monkeypatch.setattr(
        "agenteval.cli.init.map_agents_to_nodes", lambda *_: {"researcher": ["researcher"]}
    )
    monkeypatch.setattr("agenteval.cli.init.collect_init_inputs", lambda _: spec)
    monkeypatch.setattr(
        "agenteval.cli.init.review_and_approve_formalization",
        lambda *_: (spec, formalization, []),
    )
    monkeypatch.setattr("agenteval.cli.init.create_llm_client", lambda *_: object())
    monkeypatch.setattr("agenteval.cli.init.prepare_generation_inputs", lambda *_: object())
    monkeypatch.setattr("agenteval.cli.init.generate_scenarios", lambda *_: [scenario])
    monkeypatch.setattr(
        "agenteval.cli.init.review_and_approve_scenarios", lambda *_: [scenario]
    )
    result = CliRunner().invoke(
        cli_app,
        ["init", "--config", str(tmp_path / "agenteval.yaml")],
        input="y\n",
    )
    assert result.exit_code == 0, result.output
    baseline = LocalStorage(tmp_path).load_active_baseline()
    saved_scenarios = load_approved_scenarios(LocalStorage(tmp_path), baseline.version_id)
    assert baseline.version_id == "v1"
    assert saved_scenarios[0].approved is True
    assert saved_scenarios[0].specification_version == baseline.version_id
    assert "Saved approved baseline v1 and 1 approved scenario(s)." in result.output


def test_init_cli_scenario_generation_failure_keeps_approved_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _sample_config()
    spec = build_workflow_specification(
        config,
        should_do=["Answer clearly."],
        should_not_do=[],
        agent_boundaries={
            "researcher": {boundary_type: f"{boundary_type.value} rule." for boundary_type in BoundaryType}
        },
    )
    formalization = [
        FormalizationResult(
            formalization_id=f"form:{boundary_id}",
            boundary_id=boundary_id,
            status=FormalizationStatus.FORMALIZED,
            requires_user_review=False,
            approved=True,
        )
        for boundary_id in [
            f"wf:{spec.workflow_id}:should_do:1",
            *(boundary.boundary_id for agent in spec.agents for boundary in agent.boundaries),
        ]
    ]
    monkeypatch.setattr("agenteval.cli.init.load_and_validate_config", lambda _: config)
    monkeypatch.setattr("agenteval.cli.init.load_workflow", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("agenteval.cli.init.discover_nodes", lambda _: ["researcher"])
    monkeypatch.setattr(
        "agenteval.cli.init.map_agents_to_nodes", lambda *_: {"researcher": ["researcher"]}
    )
    monkeypatch.setattr("agenteval.cli.init.collect_init_inputs", lambda _: spec)
    monkeypatch.setattr(
        "agenteval.cli.init.review_and_approve_formalization",
        lambda *_: (spec, formalization, []),
    )
    monkeypatch.setattr("agenteval.cli.init.create_llm_client", lambda *_: object())
    monkeypatch.setattr("agenteval.cli.init.prepare_generation_inputs", lambda *_: object())

    def fail_generation(*_: object) -> list[Scenario]:
        raise ScenarioError("generation failed")

    monkeypatch.setattr("agenteval.cli.init.generate_scenarios", fail_generation)
    result = CliRunner().invoke(
        cli_app,
        ["init", "--config", str(tmp_path / "agenteval.yaml")],
        input="y\n",
    )
    assert result.exit_code == 1
    assert "generation failed" in result.output
    assert "Saved approved baseline" not in result.output
    baseline = LocalStorage(tmp_path).load_active_baseline()
    assert baseline.version_id == "v1"
    assert not (tmp_path / "agenteval" / "versions" / "v1" / "scenarios.json").exists()
