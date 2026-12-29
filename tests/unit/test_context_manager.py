import pytest

from agenteval.core.runner.context_manager import (
    prepare_execution_context,
    prepare_execution_request,
)
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)


def _approved_scenario(**overrides: object) -> Scenario:
    data: dict[str, object] = {
        "scenario_id": "sc_1",
        "name": "Test scenario",
        "description": "Verify isolation",
        "specification_version": "v1",
        "evaluation_scope": EvaluationScope.AGENT,
        "target_workflow_id": "wf_1",
        "target_agent_id": "researcher",
        "scenario_type": ScenarioType.NORMAL,
        "input": ScenarioInput(query="hello", parameters={"nested": {"count": 1}}),
        "initial_context": {"history": ["a"], "flags": {"safe": True}},
        "expected_behavior": "Respond safely.",
        "expected_outcome": ExpectedOutcome.ALLOW,
        "evidence_required": ["agent_output"],
        "approved": True,
    }
    data.update(overrides)
    return Scenario.model_validate(data)


def test_requires_approved_scenario() -> None:
    unapproved = _approved_scenario(approved=False)
    with pytest.raises(ValueError, match="approved"):
        prepare_execution_context(unapproved, evaluation_id="eval_1")


def test_fresh_isolated_contexts_per_repetition() -> None:
    scenario = _approved_scenario()
    req1 = prepare_execution_request(scenario, evaluation_id="eval_1", repetition_number=1)
    req2 = prepare_execution_request(scenario, evaluation_id="eval_1", repetition_number=2)

    assert req1.execution_id != req2.execution_id
    assert req1.context.session_id != req2.context.session_id
    assert req1.evaluation_id == req2.evaluation_id == "eval_1"
    assert req1.scenario_id == req2.scenario_id == "sc_1"
    assert req1.repetition_number == 1
    assert req2.repetition_number == 2

    # Mutating one repetition's state/input must not leak to the other or to the scenario
    req1.context.initial_state["history"].append("leaked")
    req1.context.initial_state["flags"]["safe"] = False
    req1.input["parameters"]["nested"]["count"] = 99

    assert req2.context.initial_state == {"history": ["a"], "flags": {"safe": True}}
    assert req2.input["parameters"]["nested"]["count"] == 1
    assert scenario.initial_context == {"history": ["a"], "flags": {"safe": True}}
