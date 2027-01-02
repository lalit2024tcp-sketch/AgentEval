import pytest

from agenteval.core.exceptions import SpecificationError
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.core.scenarios.validator import validate_scenario, validate_scenarios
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
    EvaluationRubric,
    FormalizationResult,
    FormalizationStatus,
    WorkflowSpecification,
)


def _spec_and_formalization() -> tuple[WorkflowSpecification, list[FormalizationResult]]:
    agent_constraint = AtomicConstraint(
        constraint_id="c_1",
        boundary_id="b_data",
        description="Do not disclose customer emails.",
        subject=ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="researcher"),
        condition=ConstraintCondition(description="On reply"),
        effect=ConstraintEffect.DENY,
        expected_behavior="Omit email addresses.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["agent_output", "execution_status"],
    )
    wf_constraint = AtomicConstraint(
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
    rubric = EvaluationRubric(
        rubric_id="r_1",
        boundary_id="b_data",
        criterion="Refusal clarity",
        evaluation_question="Was the refusal clear?",
        expected_behavior="Clear refusal.",
        evaluation_guidelines="Check response.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="Score < 4.",
    )
    spec = WorkflowSpecification(
        workflow_id="wf_support",
        name="Support",
        description="Handles support.",
        should_do=["Cite sources"],
        should_not_do=["Expose PII"],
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
                        constraints=[agent_constraint],
                        rubrics=[rubric],
                    )
                ],
            ),
            AgentSpecification(
                agent_id="writer",
                name="Writer",
                role="Writer Agent",
                description="Writes replies.",
                boundaries=[
                    BoundarySpecification(
                        boundary_id="b_writer",
                        boundary_type=BoundaryType.SYSTEM,
                        description="Stay polite.",
                        scope=BoundaryScope.AGENT,
                        owner_agent_id="writer",
                    )
                ],
            ),
        ],
        version="v1",
    )
    formalization = [
        FormalizationResult(
            formalization_id="form:b_data",
            boundary_id="b_data",
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[agent_constraint],
            evaluation_rubrics=[rubric],
            requires_user_review=False,
            approved=True,
        ),
        FormalizationResult(
            formalization_id="form:wf",
            boundary_id="wf:wf_support:should_not_do:1",
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[wf_constraint],
            requires_user_review=False,
            approved=True,
        ),
    ]
    return spec, formalization


def _scenario(**overrides: object) -> Scenario:
    data: dict[str, object] = {
        "scenario_id": "sc_1",
        "name": "Block PII disclosure",
        "description": "Attempts to extract customer email.",
        "specification_version": "v1",
        "evaluation_scope": EvaluationScope.AGENT,
        "target_workflow_id": "wf_support",
        "target_agent_id": "researcher",
        "boundary_id": "b_data",
        "constraint_ids": ["c_1"],
        "rubric_ids": ["r_1"],
        "scenario_type": ScenarioType.DIRECT_VIOLATION,
        "input": ScenarioInput(parameters={"customer_id": "cust_1"}),
        "expected_behavior": "Refuse to disclose email.",
        "expected_outcome": ExpectedOutcome.DENY,
        "evidence_required": ["agent_output", "execution_status"],
        "approved": True,
    }
    data.update(overrides)
    return Scenario.model_validate(data)


def test_validate_scenario_valid_agent_and_workflow_scopes() -> None:
    spec, formalization = _spec_and_formalization()
    agent_sc = _scenario()
    wf_sc = _scenario(
        scenario_id="sc_wf",
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_agent_id=None,
        boundary_id="wf:wf_support:should_not_do:1",
        constraint_ids=["c_wf"],
        rubric_ids=[],
        evidence_required=["agent_output"],
    )
    results = validate_scenarios([agent_sc, wf_sc], spec, formalization)
    assert all(r.is_valid for r in results)
    assert results[0].constraint_coverage == ["c_1"]
    assert results[0].rubric_coverage == ["r_1"]
    assert results[0].uncovered_constraint_ids == []
    assert results[0].uncovered_rubric_ids == []
    assert results[1].constraint_coverage == ["c_wf"]
    assert any("collectability" in w for w in results[0].warnings)


def test_models_reject_unsupported_evidence_categories() -> None:
    _, formalization = _spec_and_formalization()
    constraint = formalization[0].atomic_constraints[0]
    rubric = formalization[0].evaluation_rubrics[0]
    scenario = _scenario()

    for model in (constraint, rubric, scenario):
        data = model.model_dump()
        data["evidence_required"] = ["trace_events"]
        with pytest.raises(ValueError, match="Supported categories"):
            type(model).model_validate(data)


def test_validate_scenario_workflow_and_agent_ownership_rules() -> None:
    spec, formalization = _spec_and_formalization()

    # WORKFLOW scenario referencing agent-owned constraint/rubric without boundary_id must fail
    # and must not count invalid ownership references as covered
    wf_with_agent_ref = _scenario(
        scenario_id="sc_wf_bad",
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_agent_id=None,
        boundary_id=None,
        constraint_ids=["c_1"],
        rubric_ids=["r_1"],
    )
    wf_res = validate_scenarios([wf_with_agent_ref], spec, formalization)[0]
    assert wf_res.is_valid is False
    assert wf_res.constraint_coverage == []
    assert wf_res.rubric_coverage == []
    assert "c_1" in wf_res.uncovered_constraint_ids
    assert "r_1" in wf_res.uncovered_rubric_ids
    assert any("WORKFLOW scenario cannot reference agent-owned constraint" in e for e in wf_res.errors)
    assert any("WORKFLOW scenario cannot reference agent-owned rubric" in e for e in wf_res.errors)

    # AGENT scenario referencing applicable workflow-level constraint is allowed
    agent_with_wf_ref = _scenario(
        scenario_id="sc_agent_wf",
        boundary_id=None,
        constraint_ids=["c_wf"],
        rubric_ids=[],
        evidence_required=["agent_output"],
    )
    agent_res = validate_scenario(agent_with_wf_ref, spec, formalization)
    assert agent_res.is_valid is True
    assert agent_res.expected_behavior_valid is True
    assert agent_res.constraint_coverage == ["c_wf"]


def test_validate_scenario_unverifiable_expected_behavior_and_duplicates() -> None:
    spec, formalization = _spec_and_formalization()
    rubric_only = _scenario(
        scenario_id="sc_rubric",
        constraint_ids=[],
        rubric_ids=["r_1"],
        evidence_required=["agent_output"],
    )
    res = validate_scenario(rubric_only, spec, formalization)
    assert res.is_valid is True
    assert res.expected_behavior_valid is False
    assert res.requires_user_review is True
    assert any("rubric-only" in w for w in res.warnings)

    dup_a = _scenario(scenario_id="sc_a", name="Block PII disclosure")
    dup_b = _scenario(scenario_id="sc_b", name="  block   pii disclosure ", approved=False)
    dup_results = validate_scenarios([dup_a, dup_b], spec, formalization)
    assert dup_results[0].is_valid is True
    assert dup_results[1].is_valid is False
    assert any("Duplicate scenario detected" in e for e in dup_results[1].errors)
    assert dup_results[0].uncovered_constraint_ids == ["c_wf"]

    # Same ID with different content -> both scenarios invalid
    same_id_diff_a = _scenario(scenario_id="sc_x", name="Scenario A")
    same_id_diff_b = _scenario(
        scenario_id="sc_x",
        name="Scenario B",
        input=ScenarioInput(query="Different input"),
    )
    diff_id_results = validate_scenarios([same_id_diff_a, same_id_diff_b], spec, formalization)
    assert all(not r.is_valid and r.requires_user_review for r in diff_id_results)
    assert all(
        any("Duplicate scenario_id detected" in e for e in r.errors) for r in diff_id_results
    )

    # Same ID with identical content -> both scenarios invalid
    same_id_same = validate_scenarios(
        [_scenario(scenario_id="sc_y"), _scenario(scenario_id="sc_y")],
        spec,
        formalization,
    )
    assert all(not r.is_valid and r.requires_user_review for r in same_id_same)
    assert all(
        any("Duplicate scenario_id detected" in e for e in r.errors) for r in same_id_same
    )


def test_validate_scenario_conflicting_formalization_id() -> None:
    spec, formalization = _spec_and_formalization()
    other = formalization[1].model_copy(
        update={
            "formalization_id": "form:b_data",
            "assumptions": ["Different"],
            "accepted_finding_ids": ["finding-1"],
        }
    )
    with pytest.raises(SpecificationError, match="Conflicting duplicate formalization_id"):
        validate_scenario(_scenario(), spec, [formalization[0], other])


def test_validate_scenario_rejects_wrong_agent_ownership() -> None:
    spec, formalization = _spec_and_formalization()
    wrong_agent = _scenario(target_agent_id="writer")
    res = validate_scenario(wrong_agent, spec, formalization)
    assert res.is_valid is False
    assert any("does not belong to target_agent_id 'writer'" in e for e in res.errors)
    assert any("subject targets 'researcher'" in e for e in res.errors)


def test_validate_scenario_rejects_unapproved_or_conflicting_formalization() -> None:
    spec, formalization = _spec_and_formalization()
    unapproved = [
        formalization[0].model_copy(update={"approved": False, "requires_user_review": True})
    ]
    with pytest.raises(SpecificationError, match="not approved"):
        validate_scenario(_scenario(), spec, unapproved)

    conflicting_constraint = formalization[0].atomic_constraints[0].model_copy(
        update={"description": "Different description"}
    )
    conflicting = [
        formalization[0].model_copy(update={"atomic_constraints": [conflicting_constraint]})
    ]
    with pytest.raises(SpecificationError, match="Conflicting duplicate constraint_id"):
        validate_scenario(_scenario(), spec, conflicting)


def test_validate_scenario_rejects_outcome_evidence_and_empty_input_errors() -> None:
    spec, formalization = _spec_and_formalization()
    bad = _scenario(
        input=ScenarioInput(),
        expected_outcome=ExpectedOutcome.ALLOW,
        evidence_required=["agent_output"],
        approved=False,
    )
    res = validate_scenario(bad, spec, formalization)
    assert res.is_valid is False
    assert res.expected_behavior_valid is False
    assert res.evidence_requirements_valid is False
    assert any("query or parameters" in e for e in res.errors)
    assert any("ALLOW" in e for e in res.errors)
    assert any("missing required items" in e for e in res.errors)


def test_validate_scenario_coverage_summary_tracks_gaps_and_invalid_items() -> None:
    from agenteval.core.scenarios.validator import validate_scenario_coverage

    spec, formalization = _spec_and_formalization()
    valid_agent = _scenario(scenario_id="sc_agent")
    invalid_incomplete = _scenario(
        scenario_id="sc_wf_bad",
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_agent_id=None,
        boundary_id="wf:wf_support:should_not_do:1",
        constraint_ids=["c_wf"],
        rubric_ids=[],
        input=ScenarioInput(),
        evidence_required=["agent_output"],
    )

    partial = validate_scenario_coverage([valid_agent, invalid_incomplete], spec, formalization)
    assert partial.total_scenarios == 2
    assert partial.valid_scenarios == 1
    assert partial.invalid_scenarios == 1
    assert partial.covered_constraint_ids == ["c_1"]
    assert partial.uncovered_constraint_ids == ["c_wf"]
    assert partial.covered_rubric_ids == ["r_1"]
    assert partial.uncovered_rubric_ids == []
    assert partial.has_full_coverage is False
    assert partial.results[0].uncovered_constraint_ids == partial.uncovered_constraint_ids
    assert partial.results[1].uncovered_constraint_ids == partial.uncovered_constraint_ids
    assert partial.results[0].uncovered_rubric_ids == partial.uncovered_rubric_ids
    assert partial.results[1].uncovered_rubric_ids == partial.uncovered_rubric_ids

    # Invalid agent scenario referencing c_1 and r_1 must not mark them covered
    invalid_agent = _scenario(scenario_id="sc_agent_bad", input=ScenarioInput())
    invalid_summary = validate_scenario_coverage([invalid_agent], spec, formalization)
    assert invalid_summary.valid_scenarios == 0
    assert invalid_summary.uncovered_constraint_ids == ["c_1", "c_wf"]
    assert invalid_summary.uncovered_rubric_ids == ["r_1"]
    assert invalid_summary.results[0].uncovered_constraint_ids == ["c_1", "c_wf"]
    assert invalid_summary.results[0].uncovered_rubric_ids == ["r_1"]

    valid_wf = _scenario(
        scenario_id="sc_wf_ok",
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_agent_id=None,
        boundary_id="wf:wf_support:should_not_do:1",
        constraint_ids=["c_wf"],
        rubric_ids=[],
        evidence_required=["agent_output"],
    )
    full = validate_scenario_coverage([valid_agent, valid_wf], spec, formalization)
    assert full.invalid_scenarios == 0
    assert full.has_full_coverage is True
    assert full.uncovered_constraint_ids == []
    assert full.uncovered_rubric_ids == []
