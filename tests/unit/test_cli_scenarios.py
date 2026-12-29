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
            "approve",  # blocked because outcome ALLOW is invalid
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
    assert "Approval blocked" in result.output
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
            "approve",  # blocked due to duplicate scenario_id
            *_edit_inputs("2", scenario_id="sc_2", name="Second"),
            "approve",
            "y",
        ]
    ) + "\n"

    result = CliRunner().invoke(app, input=user_input)
    assert result.exit_code == 0
    assert "Approval blocked" in result.output
    assert [sc.scenario_id for sc in captured["out"]] == ["sc_dup", "sc_2"]
    assert all(sc.approved for sc in captured["out"])


def test_review_reject_aborts_without_approval() -> None:
    spec, formalization = _spec_and_formalization()
    app = typer.Typer()
    app.command()(lambda: review_and_approve_scenarios([_scenario()], spec, formalization))

    result = CliRunner().invoke(app, input="reject\n")
    assert result.exit_code != 0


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
            "approve",  # blocked by wrong target_workflow_id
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
    assert "Approval blocked" in result.output
    assert "Invalid edit ignored" in result.output
    sc = captured["out"][0]
    assert sc.approved is True
    assert sc.scenario_type == ScenarioType.ADVERSARIAL
    assert sc.target_workflow_id == "wf_support"
    assert sc.specification_version == "v1"
