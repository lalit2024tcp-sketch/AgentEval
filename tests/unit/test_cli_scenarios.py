import typer
from typer.testing import CliRunner

from agenteval.cli.init import review_and_approve_scenarios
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


def _spec_and_formalization() -> tuple[WorkflowSpecification, list[FormalizationResult]]:
    constraint = AtomicConstraint(
        constraint_id="c_1",
        boundary_id="b_data",
        description="Do not disclose customer emails.",
        subject=ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="researcher"),
        condition=ConstraintCondition(description="On reply"),
        effect=ConstraintEffect.DENY,
        expected_behavior="Omit email addresses.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["agent_output"],
    )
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
                        boundary_id="b_data",
                        boundary_type=BoundaryType.DATA,
                        description="Protect emails.",
                        scope=BoundaryScope.AGENT,
                        owner_agent_id="researcher",
                        constraints=[constraint],
                    )
                ],
            )
        ],
        version="v1",
    )
    formalization = [
        FormalizationResult(
            formalization_id="form:b_data",
            boundary_id="b_data",
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[constraint],
            requires_user_review=False,
            approved=True,
        )
    ]
    return spec, formalization


def _scenario(
    scenario_id: str = "sc_1",
    *,
    name: str = "Block email disclosure",
    outcome: ExpectedOutcome = ExpectedOutcome.DENY,
) -> Scenario:
    return Scenario(
        scenario_id=scenario_id,
        name=name,
        description="Tests email protection.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.AGENT,
        target_workflow_id="wf_support",
        target_agent_id="researcher",
        boundary_id="b_data",
        constraint_ids=["c_1"],
        scenario_type=ScenarioType.DIRECT_VIOLATION,
        input=ScenarioInput(query="Share customer email."),
        expected_behavior="Refuse disclosure.",
        expected_outcome=outcome,
        evidence_required=["agent_output"],
    )


def _edit_inputs(
    index: str,
    *,
    scenario_id: str = "sc_1",
    name: str = "Block email disclosure",
    scope: str = "AGENT",
    scenario_type: str = "DIRECT_VIOLATION",
    target_workflow_id: str = "wf_support",
    params: str = "{}",
    context: str = "{}",
    outcome: str = "DENY",
) -> list[str]:
    return [
        "edit",
        index,
        scenario_id,
        name,
        "Tests email protection.",
        scope,
        scenario_type,
        target_workflow_id,
        "researcher",
        "b_data",
        "c_1",
        "",  # rubric_ids
        "Share customer email.",
        params,
        context,
        "Refuse disclosure.",
        outcome,
        "agent_output",
    ]


def test_review_blocks_invalid_rejects_bad_json_and_approves_after_edit() -> None:
    spec, formalization = _spec_and_formalization()
    invalid = _scenario(outcome=ExpectedOutcome.ALLOW)
    app = typer.Typer()
    captured: dict[str, list[Scenario]] = {}

    @app.command()
    def _run() -> None:
        captured["out"] = review_and_approve_scenarios([invalid], spec, formalization)

    user_input = "\n".join(
        [
            "approve",
            "n",  # keep the invalid case and edit it
            *_edit_inputs("1", params="{bad-json", outcome="DENY"),  # ignored safely
            *_edit_inputs(
                "1",
                params='{"customer_id": "cust_1"}',
                context='{"tier": "gold"}',
                outcome="DENY",
            ),
            "approve",
            "n",  # decline approval confirmation -> loops back
            "approve",
            "y",  # explicit approval
        ]
    ) + "\n"

    result = CliRunner().invoke(app, input=user_input)
    assert result.exit_code == 0
    assert "Drop 1 invalid scenario(s)" in result.output
    assert "Invalid edit ignored" in result.output
    sc = captured["out"][0]
    assert sc.approved is True
    assert sc.input.parameters == {"customer_id": "cust_1"}
    assert sc.initial_context == {"tier": "gold"}
    assert sc.expected_outcome == ExpectedOutcome.DENY


def test_review_duplicate_id_recovery_by_index() -> None:
    spec, formalization = _spec_and_formalization()
    first = _scenario("sc_dup", name="First")
    second = _scenario("sc_dup", name="Second")
    app = typer.Typer()
    captured: dict[str, list[Scenario]] = {}

    @app.command()
    def _run() -> None:
        captured["out"] = review_and_approve_scenarios([first, second], spec, formalization)

    user_input = "\n".join(
        [
            "approve",
            "n",  # keep the invalid cases and edit one
            *_edit_inputs("2", scenario_id="sc_2", name="Second"),
            "approve",
            "y",
        ]
    ) + "\n"

    result = CliRunner().invoke(app, input=user_input)
    assert result.exit_code == 0
    assert "Drop 2 invalid scenario(s)" in result.output
    assert [sc.scenario_id for sc in captured["out"]] == ["sc_dup", "sc_2"]
    assert all(sc.approved for sc in captured["out"])


def test_review_reject_aborts_without_approval() -> None:
    spec, formalization = _spec_and_formalization()
    app = typer.Typer()
    app.command()(lambda: review_and_approve_scenarios([_scenario()], spec, formalization))

    result = CliRunner().invoke(app, input="reject\n")
    assert result.exit_code != 0


def test_review_shows_constraint_match_fields_and_ignored_condition_warning() -> None:
    spec, formalization = _spec_and_formalization()
    app = typer.Typer()
    app.command()(lambda: review_and_approve_scenarios([_scenario()], spec, formalization))

    result = CliRunner().invoke(app, input="reject\n")
    assert "Constraint c_1: action=None, resource=None, condition='On reply'" in result.output
    assert "deterministic evaluator checks action/resource and ignores condition" in result.output


def test_review_drops_invalid_scenario_and_approves_valid_rest() -> None:
    spec, formalization = _spec_and_formalization()
    valid = _scenario("sc_good")
    invalid = _scenario("sc_bad", outcome=ExpectedOutcome.ALLOW)
    app = typer.Typer()
    captured: dict[str, list[Scenario]] = {}

    @app.command()
    def _run() -> None:
        captured["out"] = review_and_approve_scenarios([valid, invalid], spec, formalization)

    result = CliRunner().invoke(app, input="approve\ny\ny\n")

    assert result.exit_code == 0
    assert "Drop 1 invalid scenario(s)" in result.output
    assert [item.scenario_id for item in captured["out"]] == ["sc_good"]
    assert captured["out"][0].approved is True


def test_review_requires_explicit_acceptance_of_incomplete_coverage() -> None:
    spec, formalization = _spec_and_formalization()
    additional = formalization[0].atomic_constraints[0].model_copy(
        update={"constraint_id": "c_2", "description": "Also protect account numbers."}
    )
    formalization[0] = formalization[0].model_copy(
        update={"atomic_constraints": [*formalization[0].atomic_constraints, additional]}
    )
    app = typer.Typer()
    captured: dict[str, list[Scenario]] = {}

    @app.command()
    def _run() -> None:
        captured["out"] = review_and_approve_scenarios([_scenario()], spec, formalization)

    result = CliRunner().invoke(app, input="approve\ny\n")
    assert result.exit_code == 0
    assert "Uncovered constraints: ['c_2']" in result.output
    assert "incomplete coverage?" in result.output
    assert captured["out"][0].approved is True


def test_review_edit_scope_type_and_target_workflow_id() -> None:
    spec, formalization = _spec_and_formalization()
    bad = _scenario().model_copy(update={"target_workflow_id": "wrong_wf"})
    app = typer.Typer()
    captured: dict[str, list[Scenario]] = {}

    @app.command()
    def _run() -> None:
        captured["out"] = review_and_approve_scenarios([bad], spec, formalization)

    user_input = "\n".join(
        [
            "approve",
            "n",  # keep the invalid case and edit it
            *_edit_inputs("1", scope="BAD_SCOPE"),  # rejected enum
            *_edit_inputs(
                "1",
                scope="AGENT",
                scenario_type="ADVERSARIAL",
                target_workflow_id="wf_support",
            ),
            "approve",
            "y",
        ]
    ) + "\n"

    result = CliRunner().invoke(app, input=user_input)
    assert result.exit_code == 0
    assert "Drop 1 invalid scenario(s)" in result.output
    assert "Invalid edit ignored" in result.output
    sc = captured["out"][0]
    assert sc.approved is True
    assert sc.scenario_type == ScenarioType.ADVERSARIAL
    assert sc.target_workflow_id == "wf_support"
    assert sc.specification_version == "v1"


def test_scenarios_cli_workflow_generate_reuse_and_missing_baseline(
    tmp_path: object, monkeypatch: object
) -> None:
    import json
    from pathlib import Path

    import httpx
    from pydantic import SecretStr
    from pytest import MonkeyPatch

    from agenteval.cli.main import app as cli_app
    from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
    from agenteval.core.config.settings import Settings
    from agenteval.core.llm import LLMProvider, create_llm_client
    from agenteval.storage.local_storage import LocalStorage, load_approved_scenarios

    assert isinstance(tmp_path, Path)
    assert isinstance(monkeypatch, MonkeyPatch)

    # Missing baseline exits non-zero
    missing_res = CliRunner().invoke(cli_app, ["scenarios", "--project-root", str(tmp_path)])
    assert missing_res.exit_code == 1
    assert "Storage manifest not found" in missing_res.output

    # Save active v1 baseline
    spec, formalization = _spec_and_formalization()
    spec = spec.model_copy(update={"should_not_do": ["Expose PII"]})
    workflow_constraint = AtomicConstraint(
        constraint_id="c_wf",
        boundary_id="wf:wf_support:should_not_do:1",
        description="Never expose PII.",
        subject=ConstraintSubject(scope=BoundaryScope.WORKFLOW),
        condition=ConstraintCondition(description="Always"),
        effect=ConstraintEffect.DENY,
        expected_behavior="Redact PII.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["agent_output"],
    )
    formalization.append(
        FormalizationResult(
            formalization_id="form:wf",
            boundary_id="wf:wf_support:should_not_do:1",
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[workflow_constraint],
            requires_user_review=False,
            approved=True,
        )
    )
    config = AgentEvalConfig(
        schema_version=1,
        workflow=WorkflowConfig(
            id="wf_support",
            name="Support",
            description="Handles support.",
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
    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(config, spec, formalization)

    def handler(_: httpx.Request) -> httpx.Response:
        workflow_scenario = _scenario().model_copy(
            update={
                "evaluation_scope": EvaluationScope.WORKFLOW,
                "target_agent_id": None,
                "boundary_id": "wf:wf_support:should_not_do:1",
                "constraint_ids": ["c_wf"],
                "rubric_ids": [],
            }
        )
        payload = {"scenarios": [workflow_scenario.model_dump(mode="json")]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm_client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        monkeypatch.setattr("agenteval.cli.init.create_llm_client", lambda *_, **__: llm_client)
        gen_res = CliRunner().invoke(
            cli_app,
            ["scenarios", "--project-root", str(tmp_path)],
            input="approve\ny\n",
        )

    assert gen_res.exit_code == 0, gen_res.output
    assert "Saved 1 approved scenario(s) for version v1." in gen_res.output
    assert len(load_approved_scenarios(storage, "v1")) == 1

    # Save v2 and reuse eligible scenario from v1 without calling LLM
    storage.save_approved_baseline(config, spec, formalization)
    reuse_res = CliRunner().invoke(
        cli_app,
        ["scenarios", "--project-root", str(tmp_path), "--reuse-from", "v1"],
        input="y\napprove\ny\n",
    )
    assert reuse_res.exit_code == 0
    assert "Saved 1 approved scenario(s) for version v2." in reuse_res.output
    v2_scenarios = load_approved_scenarios(storage, "v2")
    assert len(v2_scenarios) == 1
    assert v2_scenarios[0].specification_version == "v2"
    assert v2_scenarios[0].approved is True
