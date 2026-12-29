import pytest
import typer
from typer.testing import CliRunner

from agenteval.cli.init import build_workflow_specification, collect_init_inputs
from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.exceptions import SpecificationError
from agenteval.core.spec.schemas import BoundaryType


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
