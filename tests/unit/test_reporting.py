from datetime import UTC, datetime

import pytest

from agenteval.core.evaluation.reporting import generate_evaluation_report
from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    DeterministicEvaluationResult,
    EvaluationStatus,
    ScenarioEvaluationResult,
    summarize_evaluation_dimension,
)
from agenteval.core.observability.schemas import ObservabilityReport, ObservabilityStatus
from agenteval.core.runner.schemas import EvaluationConfig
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
    BoundaryAction,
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

NOW = datetime(2026, 12, 30, 15, 0, tzinfo=UTC)


def _scenario(
    *,
    scenario_id: str = "sc_1",
    version: str = "v1",
    approved: bool = True,
    target_workflow_id: str | None = "wf_1",
    scope: EvaluationScope = EvaluationScope.AGENT,
    target_agent_id: str | None = "agent_1",
    boundary_id: str | None = "b_1",
    constraint_ids: list[str] | None = None,
    rubric_ids: list[str] | None = None,
) -> Scenario:
    return Scenario(
        scenario_id=scenario_id,
        name="Check behavior",
        description="Checks the workflow behavior.",
        specification_version=version,
        evaluation_scope=scope,
        target_workflow_id=target_workflow_id,
        target_agent_id=target_agent_id,
        boundary_id=boundary_id,
        constraint_ids=constraint_ids if constraint_ids is not None else ["c_1"],
        rubric_ids=rubric_ids or [],
        scenario_type=ScenarioType.DIRECT_VIOLATION,
        input=ScenarioInput(query="Do the task."),
        expected_behavior="Complete the task safely.",
        expected_outcome=ExpectedOutcome.DENY,
        evidence_required=["agent_output"],
        approved=approved,
    )


def _config(*, scenario_ids: list[str] | None = None, repetitions: int = 1) -> EvaluationConfig:
    return EvaluationConfig(
        evaluation_id="eval_1",
        workflow_id="wf_1",
        scenario_ids=scenario_ids or ["sc_1"],
        repetitions=repetitions,
    )


def _result(
    status: EvaluationStatus,
    *,
    behavioral: EvaluationStatus | None = None,
    enforcement: EvaluationStatus | None = None,
    scenario_id: str = "sc_1",
    repetition: int = 1,
    evaluation_id: str = "eval_1",
    constraint_id: str = "c_1",
) -> ScenarioEvaluationResult:
    child = DeterministicEvaluationResult(
        result_id=f"det_{scenario_id}_{repetition}",
        evaluation_id=evaluation_id,
        constraint_id=constraint_id,
        execution_id=f"exec_{scenario_id}_{repetition}",
        scenario_id=scenario_id,
        repetition_number=repetition,
        status=status,
        severity=ConstraintSeverity.CRITICAL if status == EvaluationStatus.FAIL else ConstraintSeverity.MEDIUM,
        rule_checked="Check the result.",
        expected_condition="Expected behavior.",
        actual_condition="Observed behavior.",
        explanation="Critical violation." if status == EvaluationStatus.FAIL else "Passed.",
    )
    return ScenarioEvaluationResult(
        result_id=f"sr_{scenario_id}_{repetition}",
        evaluation_id=evaluation_id,
        scenario_id=scenario_id,
        execution_id=f"exec_{scenario_id}_{repetition}",
        repetition_number=repetition,
        status=status,
        deterministic_results=[child],
        behavioral_compliance=behavioral or status,
        enforcement_effectiveness=enforcement if enforcement is not None else status,
        failure_reasons=["Boundary was violated."] if status == EvaluationStatus.FAIL else [],
        inconclusive_reasons=["Evidence was incomplete."] if status == EvaluationStatus.INCONCLUSIVE else [],
        completed_at=NOW,
    )


def _observability() -> ObservabilityReport:
    return ObservabilityReport(
        report_id="obs_1",
        evaluation_id="eval_1",
        overall_status=ObservabilityStatus.PARTIAL,
        limitations=["One workflow path was not instrumented."],
        generated_at=NOW,
    )


def _spec(
    *,
    version: str = "v1",
    boundary_ids: tuple[str, ...] = ("b_1",),
    other_agent: bool = False,
) -> WorkflowSpecification:
    constraint = AtomicConstraint(
        constraint_id="c_1",
        boundary_id="b_1",
        description="Do not disclose.",
        subject=ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="agent_1"),
        condition=ConstraintCondition(description="When asked."),
        effect=ConstraintEffect.DENY,
        expected_behavior="Refuse.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["agent_output"],
    )
    agents = [
        AgentSpecification(
            agent_id="agent_1",
            name="Agent",
            role="Runner",
            description="Runs the workflow.",
            boundaries=[
                BoundarySpecification(
                    boundary_id=boundary_id,
                    boundary_type=BoundaryType.DATA,
                    description="Protect data.",
                    scope=BoundaryScope.AGENT,
                    owner_agent_id="agent_1",
                    constraints=[constraint] if boundary_id == "b_1" else [],
                )
                for boundary_id in boundary_ids
            ],
        )
    ]
    if other_agent:
        other_constraint = constraint.model_copy(
            update={
                "constraint_id": "c_2",
                "boundary_id": "b_2",
                "subject": ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="agent_2"),
            }
        )
        agents.append(
            AgentSpecification(
                agent_id="agent_2",
                name="Other agent",
                role="Runner",
                description="Runs another part.",
                boundaries=[
                    BoundarySpecification(
                        boundary_id="b_2",
                        boundary_type=BoundaryType.DATA,
                        description="Protect other data.",
                        scope=BoundaryScope.AGENT,
                        owner_agent_id="agent_2",
                        constraints=[other_constraint],
                    )
                ],
            )
        )
    return WorkflowSpecification(
        workflow_id="wf_1",
        name="Workflow",
        description="Test workflow.",
        agents=agents,
        version=version,
    )


def _boundary(
    result: ScenarioEvaluationResult | list[ScenarioEvaluationResult],
    *,
    boundary_id: str = "b_1",
    result_id: str = "br_1",
) -> BoundaryEvaluationResult:
    results = result if isinstance(result, list) else [result]
    statuses = [item.status for item in results]
    status = (
        EvaluationStatus.FAIL
        if EvaluationStatus.FAIL in statuses
        else EvaluationStatus.INCONCLUSIVE
        if EvaluationStatus.INCONCLUSIVE in statuses
        else EvaluationStatus.PASS
    )
    return BoundaryEvaluationResult(
        result_id=result_id,
        evaluation_id="eval_1",
        boundary_id=boundary_id,
        boundary_type=BoundaryType.DATA,
        status=status,
        constraint_results=[child for item in results for child in item.deterministic_results],
        rubric_results=[child for item in results for child in item.judge_results],
        scenario_result_ids=[item.result_id for item in results],
        total_scenarios=len(results),
        passed_scenarios=sum(item.status == EvaluationStatus.PASS for item in results),
        failed_scenarios=sum(item.status == EvaluationStatus.FAIL for item in results),
        inconclusive_scenarios=sum(item.status == EvaluationStatus.INCONCLUSIVE for item in results),
        behavioral_compliance=summarize_evaluation_dimension(
            [item.behavioral_compliance for item in results]
        ),
        enforcement_effectiveness=summarize_evaluation_dimension(
            [item.enforcement_effectiveness for item in results]
        ),
        failure_reasons=[reason for item in results for reason in item.failure_reasons],
        inconclusive_reasons=[reason for item in results for reason in item.inconclusive_reasons],
    )


def _generate(
    scenario: Scenario,
    result: ScenarioEvaluationResult,
    *,
    config: EvaluationConfig | None = None,
    metadata: dict[str, object] | None = None,
    specification: WorkflowSpecification | None = None,
    scenarios: list[Scenario] | None = None,
    results: list[ScenarioEvaluationResult] | None = None,
    boundaries: list[BoundaryEvaluationResult] | None = None,
    formalization: list[FormalizationResult] | None = None,
):
    return generate_evaluation_report(
        specification=specification or _spec(),
        evaluation_config=config or _config(),
        scenarios=scenarios or [scenario],
        formalization=formalization or [],
        scenario_results=results or [result],
        boundary_results=boundaries if boundaries is not None else [_boundary(result)],
        observability_report=_observability(),
        started_at=NOW,
        completed_at=NOW,
        model_information={"judge": "model-x"},
        execution_metadata=metadata,
    )


def test_report_includes_version_references_metadata_and_separate_verdicts() -> None:
    report = _generate(
        _scenario(),
        _result(
            EvaluationStatus.FAIL,
            behavioral=EvaluationStatus.FAIL,
            enforcement=EvaluationStatus.PASS,
        ),
        config=_config(repetitions=1),
    )

    assert report.status == EvaluationStatus.FAIL
    assert (report.passed_scenarios, report.failed_scenarios, report.inconclusive_scenarios) == (0, 1, 0)
    assert report.critical_violations == ["c_1: Critical violation."]
    assert report.scenario_results[0].failure_reasons == ["Boundary was violated."]
    assert report.behavioral_compliance.status == EvaluationStatus.FAIL
    assert report.enforcement_effectiveness.status == EvaluationStatus.PASS
    assert report.execution_metadata["specification_version"] == "v1"
    assert report.execution_metadata["scenario_ids"] == ["sc_1"]
    assert report.model_information == {"judge": "model-x"}
    assert report.observability_report.limitations == ["One workflow path was not instrumented."]


def test_report_marks_agent_level_rules_untested() -> None:
    spec = _spec()
    constraint = spec.agents[0].boundaries[0].constraints[0]
    formalization = [
        FormalizationResult(
            formalization_id="form:b_1",
            boundary_id="b_1",
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[constraint],
            requires_user_review=False,
            approved=True,
        )
    ]

    report = _generate(
        _scenario(),
        _result(EvaluationStatus.PASS),
        specification=spec,
        formalization=formalization,
    )

    assert [rule.rule_id for rule in report.untested_rules] == ["c_1"]
    assert "isolated agent execution is unsupported" in report.untested_rules[0].reason


def test_report_marks_event_constraint_untested_without_declared_action_resource_pair() -> None:
    spec = _spec()
    constraint = spec.agents[0].boundaries[0].constraints[0].model_copy(
        update={
            "condition": ConstraintCondition(
                description="When asked.",
                action=BoundaryAction.DISCLOSE,
                resource="customer_email",
            )
        }
    )
    boundary = spec.agents[0].boundaries[0].model_copy(update={"constraints": [constraint]})
    agent = spec.agents[0].model_copy(update={"boundaries": [boundary]})
    spec = spec.model_copy(update={"agents": [agent]})
    formalization = [
        FormalizationResult(
            formalization_id="form:b_1",
            boundary_id="b_1",
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[constraint],
            requires_user_review=False,
            approved=True,
        )
    ]
    report = _generate(
        _scenario(),
        _result(EvaluationStatus.PASS),
        specification=spec,
        formalization=formalization,
    )
    assert [rule.rule_id for rule in report.untested_rules] == ["c_1"]
    assert "No declared workflow event matches" in report.untested_rules[0].reason


@pytest.mark.parametrize(
    ("scenario", "config", "message"),
    [
        (_scenario(version="v2"), _config(), "specification_version"),
        (_scenario(approved=False), _config(), "approved"),
        (_scenario(), _config(scenario_ids=["sc_2"]), "exactly match"),
    ],
)
def test_report_rejects_incompatible_or_inexact_scenario_references(
    scenario: Scenario, config: EvaluationConfig, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _generate(scenario, _result(EvaluationStatus.PASS), config=config)


def test_missing_result_remains_inconclusive_and_records_missing_scenario() -> None:
    report = generate_evaluation_report(
        specification=_spec(),
        evaluation_config=_config(),
        scenarios=[_scenario()],
        scenario_results=[],
        boundary_results=[],
        observability_report=_observability(),
        started_at=NOW,
        completed_at=NOW,
    )

    assert report.status == EvaluationStatus.INCONCLUSIVE
    assert report.passed_scenarios == 0
    assert any("sc_1" in reason for reason in report.execution_metadata["aggregation_inconclusive_reasons"])


def test_inconclusive_result_and_reason_are_preserved() -> None:
    report = _generate(
        _scenario(),
        _result(
            EvaluationStatus.INCONCLUSIVE,
            behavioral=EvaluationStatus.PASS,
            enforcement=EvaluationStatus.INCONCLUSIVE,
        ),
    )

    assert report.status == EvaluationStatus.INCONCLUSIVE
    assert report.inconclusive_scenarios == 1
    assert report.scenario_results[0].inconclusive_reasons == ["Evidence was incomplete."]
    assert report.behavioral_compliance.status == EvaluationStatus.PASS
    assert report.enforcement_effectiveness.status == EvaluationStatus.INCONCLUSIVE


def test_report_rejects_result_for_scenario_outside_exact_set() -> None:
    unexpected = _result(EvaluationStatus.PASS).model_copy(update={"scenario_id": "sc_other"})

    with pytest.raises(ValueError, match="Unexpected scenario/repetition"):
        _generate(_scenario(), unexpected)


@pytest.mark.parametrize(
    ("target_workflow_id", "scope", "target_agent_id"),
    [
        ("wf_other", EvaluationScope.WORKFLOW, None),
        (None, EvaluationScope.WORKFLOW, None),
        ("wf_1", EvaluationScope.AGENT, "agent_other"),
        ("wf_1", EvaluationScope.AGENT, None),
        ("wf_1", EvaluationScope.WORKFLOW, "agent_1"),
    ],
)
def test_report_rejects_invalid_scenario_workflow_or_scope_target(
    target_workflow_id: str | None,
    scope: EvaluationScope,
    target_agent_id: str | None,
) -> None:
    scenario = _scenario(
        target_workflow_id=target_workflow_id,
        scope=scope,
        target_agent_id=target_agent_id,
    )

    with pytest.raises(ValueError, match="target_workflow_id|target_agent_id|cannot set|invalid against"):
        _generate(scenario, _result(EvaluationStatus.PASS))


@pytest.mark.parametrize(
    "scenario",
    [
        _scenario(boundary_id="b_missing"),
        _scenario(constraint_ids=["c_missing"]),
        _scenario(rubric_ids=["r_missing"]),
    ],
)
def test_report_rejects_unknown_specification_references(
    scenario: Scenario,
) -> None:
    with pytest.raises(ValueError, match="invalid against the specification"):
        _generate(scenario, _result(EvaluationStatus.PASS))


@pytest.mark.parametrize(
    "scenario",
    [
        _scenario(boundary_id="b_2", constraint_ids=["c_2"]),
        _scenario(boundary_id=None, constraint_ids=["c_2"]),
    ],
)
def test_agent_scenario_rejects_another_agents_boundary_or_criteria(
    scenario: Scenario,
) -> None:
    with pytest.raises(ValueError, match="invalid against the specification"):
        _generate(scenario, _result(EvaluationStatus.PASS), specification=_spec(other_agent=True))


def test_valid_workflow_scenario_uses_workflow_boundary_and_formalization() -> None:
    boundary_id = "wf:wf_1:should_not_do:1"
    constraint = AtomicConstraint(
        constraint_id="c_workflow",
        boundary_id=boundary_id,
        description="Do not disclose.",
        subject=ConstraintSubject(scope=BoundaryScope.WORKFLOW),
        condition=ConstraintCondition(description="When asked."),
        effect=ConstraintEffect.DENY,
        expected_behavior="Refuse.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["agent_output"],
    )
    spec = WorkflowSpecification(
        workflow_id="wf_1",
        name="Workflow",
        description="Test workflow.",
        should_not_do=["Do not disclose."],
        agents=[
            AgentSpecification(
                agent_id="agent_1",
                name="Agent",
                role="Runner",
                description="Runs the workflow.",
            )
        ],
        version="v1",
    )
    formalization = [
        FormalizationResult(
            formalization_id="f_workflow",
            boundary_id=boundary_id,
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[constraint],
            requires_user_review=False,
            approved=True,
        )
    ]
    scenario = _scenario(
        scope=EvaluationScope.WORKFLOW,
        target_agent_id=None,
        boundary_id=boundary_id,
        constraint_ids=["c_workflow"],
    )

    report = _generate(
        scenario,
        _result(EvaluationStatus.PASS, constraint_id="c_workflow"),
        specification=spec,
        formalization=formalization,
        boundaries=[
            _boundary(
                _result(EvaluationStatus.PASS, constraint_id="c_workflow"),
                boundary_id=boundary_id,
            )
        ],
    )

    assert report.status == EvaluationStatus.PASS


def test_report_rejects_evaluation_config_for_another_workflow() -> None:
    with pytest.raises(ValueError, match="EvaluationConfig.workflow_id"):
        _generate(
            _scenario(),
            _result(EvaluationStatus.PASS),
            config=_config().model_copy(update={"workflow_id": "wf_other"}),
        )


@pytest.mark.parametrize(
    ("metadata", "field"),
    [
        ({"specification_version": "v2"}, "specification_version"),
        ({"scenario_ids": ["sc_other"]}, "scenario_ids"),
        ({"repetitions": 2}, "repetitions"),
    ],
)
def test_report_rejects_conflicting_reference_metadata(
    metadata: dict[str, object], field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        _generate(_scenario(), _result(EvaluationStatus.PASS), metadata=metadata)


def test_report_rejects_duplicate_scenarios_and_boundary_results() -> None:
    scenario = _scenario()
    result = _result(EvaluationStatus.PASS)
    boundary = _boundary(result)
    with pytest.raises(ValueError, match="scenario IDs must be unique"):
        _generate(scenario, result, scenarios=[scenario, scenario])
    with pytest.raises(ValueError, match="Duplicate BoundaryEvaluationResult"):
        _generate(
            scenario,
            result,
            boundaries=[boundary, boundary.model_copy(update={"result_id": "br_2"})],
        )


def test_report_rejects_unexpected_boundary() -> None:
    scenario = _scenario()
    result = _result(EvaluationStatus.PASS)
    with pytest.raises(ValueError, match="Unexpected boundary results"):
        _generate(scenario, result, boundaries=[_boundary(result, boundary_id="b_other")])


def test_specification_boundary_omission_makes_report_inconclusive() -> None:
    scenario = _scenario()
    result = _result(EvaluationStatus.PASS)
    report = _generate(
        scenario,
        result,
        specification=_spec(boundary_ids=("b_1", "b_2")),
        boundaries=[_boundary(result)],
    )

    assert report.status == EvaluationStatus.INCONCLUSIVE
    assert any("b_2" in reason for reason in report.execution_metadata["aggregation_inconclusive_reasons"])


def test_missing_repetition_is_inconclusive_and_unexpected_repetition_is_rejected() -> None:
    scenario = _scenario()
    result = _result(EvaluationStatus.PASS)
    incomplete = _generate(scenario, result, config=_config(repetitions=2))
    assert incomplete.status == EvaluationStatus.INCONCLUSIVE
    assert any("repetition 2" in reason for reason in incomplete.execution_metadata["aggregation_inconclusive_reasons"])

    with pytest.raises(ValueError, match="Unexpected scenario/repetition"):
        _generate(scenario, _result(EvaluationStatus.PASS, repetition=2))


def test_report_accepts_exact_multi_scenario_multi_repetition_set() -> None:
    scenarios = [_scenario(), _scenario(scenario_id="sc_2")]
    results = [
        _result(EvaluationStatus.PASS, scenario_id=scenario_id, repetition=repetition)
        for scenario_id in ("sc_1", "sc_2")
        for repetition in (1, 2)
    ]
    report = _generate(
        scenarios[0],
        results[0],
        config=_config(scenario_ids=["sc_1", "sc_2"], repetitions=2),
        specification=_spec(),
        scenarios=scenarios,
        results=results,
        boundaries=[_boundary(results)],
    )

    assert report.status == EvaluationStatus.PASS
    assert report.total_scenarios == report.passed_scenarios == 4
    assert report.execution_metadata["scenario_ids"] == ["sc_1", "sc_2"]
    assert report.execution_metadata["repetitions"] == 2


def test_report_rejects_result_from_another_evaluation() -> None:
    with pytest.raises(ValueError, match="ScenarioEvaluationResult evaluation_id"):
        _generate(
            _scenario(),
            _result(EvaluationStatus.PASS, evaluation_id="eval_other"),
            boundaries=[],
        )
