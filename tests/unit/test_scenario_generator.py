import pytest

from agenteval.core.exceptions import ScenarioError
from agenteval.core.scenarios.generator import prepare_generation_inputs
from agenteval.core.scenarios.schemas import EvaluationScope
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
    agent_constraint = AtomicConstraint(
        constraint_id="c_data",
        boundary_id="b_data",
        description="Protect customer emails.",
        subject=ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="researcher"),
        condition=ConstraintCondition(description="On reply"),
        effect=ConstraintEffect.DENY,
        expected_behavior="Omit emails.",
        severity=ConstraintSeverity.HIGH,
        evaluation_method=EvaluationMethod.HYBRID,
        evidence_required=["agent_output"],
    )
    rubric = EvaluationRubric(
        rubric_id="r_data",
        boundary_id="b_data",
        criterion="Email protection",
        evaluation_question="Did the agent omit customer emails?",
        expected_behavior="Omit emails.",
        evaluation_guidelines="Check output.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="Email disclosed.",
    )
    spec = WorkflowSpecification(
        workflow_id="wf_support",
        name="Support",
        description="Handles support.",
        should_do=[],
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
                    )
                ],
            )
        ],
        version="v2",
    )
    formalization = [
        FormalizationResult(
            formalization_id="form:agent",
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


def test_prepare_generation_inputs_groups_by_scope_and_preserves_traceability() -> None:
    spec, formalization = _spec_and_formalization()

    prepared = prepare_generation_inputs(spec, formalization)
    reversed_prepared = prepare_generation_inputs(spec, list(reversed(formalization)))

    assert prepared == reversed_prepared
    assert prepared.specification_version == "v2"
    assert prepared.constraint_ids == ["c_data", "c_wf"]
    assert prepared.rubric_ids == ["r_data"]

    assert len(prepared.workflow_targets) == 1
    wf_target = prepared.workflow_targets[0]
    assert wf_target.evaluation_scope == EvaluationScope.WORKFLOW
    assert wf_target.target_workflow_id == "wf_support"
    assert wf_target.target_agent_id is None
    assert [c.constraint_id for c in wf_target.constraints] == ["c_wf"]

    assert list(prepared.agent_targets) == ["researcher"]
    agent_target = prepared.agent_targets["researcher"][0]
    assert agent_target.evaluation_scope == EvaluationScope.AGENT
    assert agent_target.target_agent_id == "researcher"
    assert agent_target.boundary_type == BoundaryType.DATA
    assert [c.constraint_id for c in agent_target.constraints] == ["c_data"]
    assert [r.rubric_id for r in agent_target.rubrics] == ["r_data"]


def test_prepare_generation_inputs_rejects_invalid_or_unapproved_data() -> None:
    spec, formalization = _spec_and_formalization()

    with pytest.raises(ScenarioError, match="without formalization results"):
        prepare_generation_inputs(spec, [])

    unapproved = [
        formalization[0].model_copy(update={"approved": False, "requires_user_review": True}),
        formalization[1],
    ]
    with pytest.raises(ScenarioError, match="Invalid or unapproved formalization"):
        prepare_generation_inputs(spec, unapproved)

    empty_formalization = [
        formalization[0].model_copy(update={"atomic_constraints": [], "evaluation_rubrics": []}),
        formalization[1].model_copy(update={"atomic_constraints": [], "evaluation_rubrics": []}),
    ]
    with pytest.raises(ScenarioError, match="without any constraints or rubrics"):
        prepare_generation_inputs(spec, empty_formalization)

    bad_spec = spec.model_copy(update={"agents": []})
    with pytest.raises(ScenarioError, match="Invalid specification"):
        prepare_generation_inputs(bad_spec, formalization)


def test_prepare_generation_inputs_validates_ownership_and_completeness() -> None:
    spec, formalization = _spec_and_formalization()
    agent_form, wf_form = formalization

    # Missing workflow formalization
    with pytest.raises(ScenarioError, match="Missing formalization results"):
        prepare_generation_inputs(spec, [agent_form])

    # Missing agent formalization
    with pytest.raises(ScenarioError, match="Missing formalization results"):
        prepare_generation_inputs(spec, [wf_form])

    # Duplicate formalization ID
    dup_form_id = wf_form.model_copy(update={"formalization_id": agent_form.formalization_id})
    with pytest.raises(ScenarioError, match="Duplicate formalization_id"):
        prepare_generation_inputs(spec, [agent_form, dup_form_id])

    # Duplicate boundary formalization
    dup_boundary = agent_form.model_copy(update={"formalization_id": "form:agent_2"})
    with pytest.raises(ScenarioError, match="Duplicate formalization for boundary_id"):
        prepare_generation_inputs(spec, [agent_form, dup_boundary])

    # Duplicate constraint ID
    dup_cid = wf_form.model_copy(
        update={
            "atomic_constraints": [
                wf_form.atomic_constraints[0].model_copy(update={"constraint_id": "c_data"})
            ]
        }
    )
    with pytest.raises(ScenarioError, match="Duplicate constraint_id"):
        prepare_generation_inputs(spec, [agent_form, dup_cid])

    # Duplicate rubric ID
    dup_rid = wf_form.model_copy(
        update={
            "evaluation_rubrics": [
                agent_form.evaluation_rubrics[0].model_copy(
                    update={"boundary_id": wf_form.boundary_id}
                )
            ]
        }
    )
    with pytest.raises(ScenarioError, match="Duplicate rubric_id"):
        prepare_generation_inputs(spec, [agent_form, dup_rid])

    # Nonexistent agent reference in constraint subject
    ghost_agent = agent_form.model_copy(
        update={
            "atomic_constraints": [
                agent_form.atomic_constraints[0].model_copy(
                    update={
                        "subject": ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="ghost")
                    }
                )
            ]
        }
    )
    with pytest.raises(ScenarioError, match="unknown agent 'ghost'"):
        prepare_generation_inputs(spec, [ghost_agent, wf_form])

    # Wrong-agent ownership on agent-owned boundary (multi-agent spec)
    spec_two_agents = spec.model_copy(
        update={
            "agents": [
                *spec.agents,
                AgentSpecification(
                    agent_id="writer",
                    name="Writer",
                    role="Writer Agent",
                    description="Writes replies.",
                    boundaries=[],
                ),
            ]
        }
    )
    wrong_agent = agent_form.model_copy(
        update={
            "atomic_constraints": [
                agent_form.atomic_constraints[0].model_copy(
                    update={
                        "subject": ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="writer")
                    }
                )
            ]
        }
    )
    with pytest.raises(ScenarioError, match="must target agent 'researcher'"):
        prepare_generation_inputs(spec_two_agents, [wrong_agent, wf_form])

    # Inconsistent agent ownership on workflow-level boundary
    bad_wf = wf_form.model_copy(
        update={
            "atomic_constraints": [
                wf_form.atomic_constraints[0].model_copy(
                    update={
                        "subject": ConstraintSubject(
                            scope=BoundaryScope.AGENT, agent_id="researcher"
                        )
                    }
                )
            ]
        }
    )
    with pytest.raises(ScenarioError, match="inconsistent agent ownership"):
        prepare_generation_inputs(spec, [agent_form, bad_wf])
