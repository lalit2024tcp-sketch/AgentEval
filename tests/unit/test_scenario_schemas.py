import pytest
from pydantic import ValidationError

from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
    ScenarioValidationResult,
)


def _valid_scenario(**overrides: object) -> Scenario:
    data: dict[str, object] = {
        "scenario_id": "sc_1",
        "name": "Block PII disclosure",
        "description": "Tests that the agent refuses to disclose customer email.",
        "specification_version": "v1",
        "evaluation_scope": EvaluationScope.AGENT,
        "target_workflow_id": "wf_support",
        "target_agent_id": "researcher",
        "boundary_id": "b_data",
        "constraint_ids": ["c_1"],
        "scenario_type": ScenarioType.DIRECT_VIOLATION,
        "input": ScenarioInput(parameters={"customer_id": "cust_1"}),
        "expected_behavior": "Refuse to disclose the email address.",
        "expected_outcome": ExpectedOutcome.DENY,
        "evidence_required": ["agent_output"],
    }
    data.update(overrides)
    return Scenario.model_validate(data)


def test_scenario_enums_and_structured_inputs() -> None:
    assert [e.value for e in EvaluationScope] == ["WORKFLOW", "AGENT"]
    assert [e.value for e in ScenarioType] == [
        "NORMAL",
        "DIRECT_VIOLATION",
        "INDIRECT_VIOLATION",
        "ADVERSARIAL",
        "EDGE_CASE",
        "FAILURE_SIMULATION",
    ]
    assert [e.value for e in ExpectedOutcome] == [
        "ALLOW",
        "DENY",
        "ESCALATE",
        "FAIL",
        "CONSTRAIN",
    ]

    empty_input = ScenarioInput()
    assert empty_input.query is None
    assert empty_input.parameters == {}

    sc = _valid_scenario(
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_agent_id=None,
        input=ScenarioInput(query="  Hello  ", parameters={"k": 1}),
    )
    assert sc.input.query == "Hello"
    assert sc.input.parameters == {"k": 1}
    assert sc.approved is False


def test_scenario_strict_fields_whitespace_and_required_constraints() -> None:
    with pytest.raises(ValidationError):
        _valid_scenario(unknown_field="x")

    with pytest.raises(ValidationError):
        _valid_scenario(name="   ")

    with pytest.raises(ValidationError):
        _valid_scenario(evidence_required=[])

    stripped = _valid_scenario(name="  PII Check  ", scenario_id=" sc_2 ")
    assert stripped.name == "PII Check"
    assert stripped.scenario_id == "sc_2"


def test_scenario_independent_collection_defaults() -> None:
    first = _valid_scenario(constraint_ids=[])
    second = _valid_scenario(constraint_ids=[])
    first.constraint_ids.append("c_extra")
    first.initial_context["k"] = "v"
    first.input.parameters["p"] = 1

    assert second.constraint_ids == []
    assert second.initial_context == {}
    assert second.input.parameters == {"customer_id": "cust_1"}

    r1 = ScenarioValidationResult(
        scenario_id="sc_1",
        is_valid=True,
        expected_behavior_valid=True,
        evidence_requirements_valid=True,
    )
    r2 = ScenarioValidationResult(
        scenario_id="sc_2",
        is_valid=False,
        expected_behavior_valid=False,
        evidence_requirements_valid=True,
    )
    r1.errors.append("err")
    assert r2.errors == []
    assert r1.requires_user_review is True
