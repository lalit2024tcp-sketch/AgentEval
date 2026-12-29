import json

from pathlib import Path

import httpx
import pytest
import typer
from pydantic import SecretStr
from typer.testing import CliRunner

from agenteval.cli.init import (
    build_workflow_specification,
    collect_init_inputs,
    review_and_approve_formalization,
    run_init,
)
from agenteval.cli.main import app as cli_app
from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.config.settings import Settings
from agenteval.core.exceptions import SpecificationError
from agenteval.core.llm import LLMProvider, create_llm_client
from agenteval.core.spec.schemas import (
    AgentSpecification,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    FormalizationResult,
    FormalizationStatus,
    WorkflowSpecification,
)
from agenteval.storage.local_storage import LocalStorage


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


def test_review_and_approve_formalization_blocks_ambiguity_then_approves_after_revision() -> None:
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

    # First run: workflow boundary has a critical ambiguity (blocks approval).
    # Second run (after user revises workflow): clean FORMALIZED output -> user approves.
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
        {"ambiguities": [], "assumptions": ["Applies to all outputs."], "conflicts": []},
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
            "workflow",  # revise workflow after blocked approval
            "",  # empty should_do
            "Never expose customer emails or SSNs",
            "",  # end should_not_do
            "y",  # approve after clean formalization
        ]
    ) + "\n"

    result = CliRunner().invoke(app, input=user_input)
    assert result.exit_code == 0
    assert "Approval blocked" in result.output

    approved_spec, approved_results = captured["out"]  # type: ignore[misc]
    assert approved_spec.should_not_do == ["Never expose customer emails or SSNs"]
    assert len(approved_results) == 6
    assert all(r.status == FormalizationStatus.FORMALIZED for r in approved_results)
    assert all(r.approved is True and r.requires_user_review is False for r in approved_results)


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
    monkeypatch.setattr("agenteval.cli.init.load_workflow", lambda _: object())
    monkeypatch.setattr("agenteval.cli.init.discover_nodes", lambda _: ["researcher"])
    app = typer.Typer()
    app.command()(lambda: run_init(cfg_file, tmp_path / "fresh"))
    res_discovery = CliRunner().invoke(app, input="n\n")
    assert res_discovery.exit_code != 0
    assert not (tmp_path / "fresh" / "agenteval" / "manifest.json").exists()
