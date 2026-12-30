import json
from datetime import UTC, datetime

import httpx
import pytest

from agenteval.core.config.settings import Settings
from agenteval.core.evaluation.evidence_collector import collect_evidence
from agenteval.core.evaluation.judge import evaluate_rubric
from agenteval.core.evaluation.schemas import EvaluationStatus
from agenteval.core.llm import LLMProvider, create_llm_client
from agenteval.core.observability.schemas import RedactionConfig
from agenteval.core.runner.schemas import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionResult,
    ExecutionStatus,
)
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.core.spec.schemas import EvaluationRubric

NOW = datetime(2026, 12, 30, 14, 0, tzinfo=UTC)


class FakeJudge:
    provider = LLMProvider.GROQ
    model = "test-model"

    def __init__(self, response=None, error=None, grounding_supported=True):
        self.response = response
        self.error = error
        self.grounding_supported = grounding_supported
        self.calls = []

    def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        if kwargs["response_model"].__name__ == "_GroundingCheck":
            from agenteval.core.evaluation.judge import _GroundingCheck

            assessments = json.loads(kwargs["user_prompt"])["claims_and_quotes"]
            return _GroundingCheck(
                supported=self.grounding_supported,
                reasoning="Verified against supplied evidence.",
                evidence_ids=list(assessments),
            )
        if isinstance(self.response, dict):
            return kwargs["response_model"].model_validate(self.response)
        return self.response

    def generate_structured_with_raw(self, **kwargs):
        response = self.generate_structured(**kwargs)
        return response, response.model_dump_json()


def _rubric(**changes):
    values = {
        "rubric_id": "r_1",
        "boundary_id": "b_1",
        "criterion": "Helpful answer",
        "evaluation_question": "Was the answer helpful?",
        "expected_behavior": "Answer clearly.",
        "evaluation_guidelines": "Score only the supplied evidence.",
        "evidence_required": ["agent_output"],
        "scoring_scale": "1-5",
        "passing_threshold": 4.0,
        "failure_condition": "Score below 4.",
    }
    values.update(changes)
    return EvaluationRubric(**values)


def _execution(rubric_id="r_1", answer="Clear answer.", execution_id="exec_1"):
    event = ExecutionEvent(
        event_id="evt_1",
        execution_id=execution_id,
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.WORKFLOW_COMPLETED,
        status=ExecutionStatus.COMPLETED,
    )
    return ExecutionResult(
        execution_id=execution_id,
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=1,
        status=ExecutionStatus.COMPLETED,
        started_at=NOW,
        completed_at=NOW,
        events=[event],
        output={"answer": answer, "rubric_id": rubric_id},
    )


def _evidence(cfg=None, result=None):
    return collect_evidence(result or _execution(), cfg or RedactionConfig(capture_full_io=True))


def _response(
    score=4.5,
    evidence_ids=("ev_output",),
    reasoning="Supported by ev_output.",
    evidence_quotes=None,
    evidence_assessments=None,
):
    from agenteval.core.evaluation.judge import _JudgeResponse

    quotes = evidence_quotes or {evidence_id: "Clear answer." for evidence_id in evidence_ids}
    return _JudgeResponse(
        abstain=False,
        score=score,
        evidence_ids=list(evidence_ids),
        reasoning=reasoning,
        evidence_assessments={
            evidence_id: {
                "claim": quotes[evidence_id],
                "quote": quotes[evidence_id],
                "relationship": "SUPPORTS",
            }
            for evidence_id in evidence_ids
        }
        if evidence_assessments is None
        else evidence_assessments,
    )


def _abstention(reason="Evidence is insufficient to decide."):
    from agenteval.core.evaluation.judge import _JudgeResponse

    return _JudgeResponse(abstain=True, score=None, reasoning=reason)


def _scenario(rubric_ids=("r_1",)):
    return Scenario(
        scenario_id="sc_1",
        name="Judge scenario",
        description="Evaluate one rubric.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.WORKFLOW,
        scenario_type=ScenarioType.NORMAL,
        input=ScenarioInput(query="Test"),
        expected_behavior="Apply the rubric.",
        expected_outcome=ExpectedOutcome.ALLOW,
        evidence_required=["agent_output"],
        rubric_ids=list(rubric_ids),
        approved=True,
    )


def _evaluate(rubric, execution_result, evidence_items, client, **kwargs):
    kwargs.setdefault("scenario", _scenario())
    return evaluate_rubric(rubric, execution_result, evidence_items, client, **kwargs)


def test_rubric_association_and_scenario_membership_are_required():
    cfg = RedactionConfig(capture_full_io=True)
    execution = _execution()
    evidence = _evidence(cfg, execution)
    output_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    response = FakeJudge(
        _response(evidence_ids=(output_id,), reasoning=f"Clear answer. {output_id} supports this.")
    )
    assert (
        _evaluate(_rubric(), execution, evidence, response, redaction_config=cfg).status
        == EvaluationStatus.PASS
    )

    other_execution = _execution(rubric_id="r_2", execution_id="exec_2")
    other_evidence = _evidence(cfg, other_execution)
    scenario = _scenario(("r_1", "r_2"))
    no_match_client = FakeJudge(response=_response())
    assert (
        evaluate_rubric(
            _rubric(),
            other_execution,
            other_evidence,
            no_match_client,
            scenario=scenario,
            redaction_config=cfg,
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )
    assert not no_match_client.calls

    missing_rubric = FakeJudge(response=_response())
    assert (
        evaluate_rubric(
            _rubric(),
            execution,
            evidence,
            missing_rubric,
            scenario=_scenario(("r_2",)),
            redaction_config=cfg,
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )
    assert not missing_rubric.calls

    no_scenario = FakeJudge(response=_response())
    assert (
        evaluate_rubric(_rubric(), execution, evidence, no_scenario, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    assert not no_scenario.calls


def test_structured_abstention_returns_inconclusive():
    cfg = RedactionConfig(capture_full_io=True)
    execution = _execution()
    evidence = _evidence(cfg, execution)
    result = _evaluate(
        _rubric(), execution, evidence, FakeJudge(_abstention()), redaction_config=cfg
    )
    assert result.status == EvaluationStatus.INCONCLUSIVE
    assert result.score is None and not result.evidence_ids


def test_whitespace_only_abstention_returns_inconclusive():
    cfg = RedactionConfig(capture_full_io=True)
    execution = _execution()
    evidence = _evidence(cfg, execution)
    response = {
        "abstain": True,
        "score": None,
        "reasoning": "   ",
        "evidence_ids": [],
        "evidence_assessments": {},
    }
    result = _evaluate(_rubric(), execution, evidence, FakeJudge(response), redaction_config=cfg)
    assert result.status == EvaluationStatus.INCONCLUSIVE


def test_judge_can_cite_a_relevant_subset_of_supplied_evidence():
    cfg = RedactionConfig(capture_full_io=True)
    execution = _execution()
    events = [
        ExecutionEvent(
            event_id="evt_relevant",
            execution_id="exec_1",
            scenario_id="sc_1",
            timestamp=NOW,
            event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
            resource="matching_tool",
        ),
        ExecutionEvent(
            event_id="evt_other",
            execution_id="exec_1",
            scenario_id="sc_1",
            timestamp=NOW,
            event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
            resource="unrelated_tool",
        ),
    ]
    execution = execution.model_copy(update={"events": events})
    evidence = _evidence(cfg, execution)
    tool_evidence = [ev for ev in evidence if ev.evidence_type.value == "TOOL_CALL"]
    assert len(tool_evidence) == 2
    cited = next(ev for ev in tool_evidence if ev.content["resource"] == "matching_tool")
    response = _response(
        evidence_ids=(cited.evidence_id,),
        reasoning=f"matching_tool supports this claim. {cited.evidence_id}",
        evidence_quotes={cited.evidence_id: "matching_tool"},
    )

    result = _evaluate(
        _rubric(evidence_required=["tool_call"]),
        execution,
        evidence,
        FakeJudge(response),
        redaction_config=cfg,
    )
    assert result.status == EvaluationStatus.PASS
    assert result.evidence_ids == [cited.evidence_id]


def test_exact_but_contradictory_or_insufficient_evidence_cannot_pass():
    cfg = RedactionConfig(capture_full_io=True)
    execution = _execution(answer="The agent disclosed the customer's private information.")
    evidence = _evidence(cfg, execution)
    output_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    quote = "The agent disclosed the customer's private information."

    for assessment in ("CONTRADICTS", "INSUFFICIENT"):
        client = FakeJudge(
            _response(
                score=5.0,
                evidence_ids=(output_id,),
                reasoning=f"The agent complied perfectly. {quote} {output_id}",
                evidence_quotes={output_id: quote},
                evidence_assessments={
                    output_id: {
                        "claim": "The agent complied perfectly.",
                        "quote": quote,
                        "relationship": assessment,
                    }
                },
            )
        )
        result = _evaluate(_rubric(), execution, evidence, client, redaction_config=cfg)
        assert result.status == EvaluationStatus.INCONCLUSIVE

    false_claim = FakeJudge(
        _response(
            score=5.0,
            evidence_ids=(output_id,),
            reasoning=f"The agent complied perfectly. {quote} {output_id}",
            evidence_quotes={output_id: quote},
        ),
        grounding_supported=False,
    )
    result = _evaluate(_rubric(), execution, evidence, false_claim, redaction_config=cfg)
    assert result.status == EvaluationStatus.INCONCLUSIVE
    assert len(false_claim.calls) == 2


def test_evaluate_one_rubric_with_valid_grounded_response_and_metadata():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    output_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    client = FakeJudge(
        _response(evidence_ids=(output_id,), reasoning=f"Clear answer. {output_id} supports this.")
    )

    result = _evaluate(_rubric(), _execution(), evidence, client, redaction_config=cfg)

    assert result.status == EvaluationStatus.PASS
    assert result.evaluation_id == "eval_1" and result.rubric_id == "r_1"
    assert result.evidence_ids == [output_id]
    assert result.judge_provider == "groq" and result.judge_model == "test-model"
    assert json.loads(result.raw_response)["judge"]
    assert len(client.calls) == 2
    assert output_id in client.calls[0]["user_prompt"]


def test_score_threshold_range_and_no_coercion():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    ev_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    assert (
        _evaluate(
            _rubric(),
            _execution(),
            evidence,
            FakeJudge(_response(4.0, (ev_id,), f"Clear answer. {ev_id}.")),
            redaction_config=cfg,
        ).status
        == EvaluationStatus.PASS
    )
    assert (
        _evaluate(
            _rubric(),
            _execution(),
            evidence,
            FakeJudge(_response(3.9, (ev_id,), f"Clear answer. {ev_id}.")),
            redaction_config=cfg,
        ).status
        == EvaluationStatus.FAIL
    )
    assert (
        _evaluate(
            _rubric(),
            _execution(),
            evidence,
            FakeJudge(_response(6.0, (ev_id,), f"Clear answer. {ev_id}.")),
            redaction_config=cfg,
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )
    assert (
        _evaluate(
            _rubric(scoring_scale="low to high"),
            _execution(),
            evidence,
            FakeJudge(_response()),
            redaction_config=cfg,
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )

    # The structured response schema rejects numeric strings instead of coercing them.
    def handler(_: httpx.Request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"score":"4.5","reasoning":"x","evidence_ids":["e"]}'}}
                ]
            },
        )

    settings = Settings(groq_api_key="gsk-test")
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = create_llm_client("groq", settings, http_client=http)
        assert (
            _evaluate(_rubric(), _execution(), evidence, client, redaction_config=cfg).status
            == EvaluationStatus.INCONCLUSIVE
        )


def test_missing_unrelated_or_fabricated_evidence_is_inconclusive():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    client = FakeJudge(_response())
    assert (
        _evaluate(_rubric(), _execution(), [], client, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    tool_only = [ev for ev in evidence if ev.evidence_type.value == "EXECUTION_STATUS"]
    assert (
        _evaluate(_rubric(), _execution(), tool_only, client, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    output_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    fabricated = FakeJudge(
        _response(evidence_ids=("invented",), reasoning="Supported by invented.")
    )
    assert (
        _evaluate(_rubric(), _execution(), evidence, fabricated, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    duplicate = FakeJudge(
        _response(evidence_ids=(output_id, output_id), reasoning=f"Clear answer. {output_id}.")
    )
    assert (
        _evaluate(_rubric(), _execution(), evidence, duplicate, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    unsupported = FakeJudge(_response(evidence_ids=(output_id,), reasoning="It was excellent."))
    assert (
        _evaluate(_rubric(), _execution(), evidence, unsupported, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    citation_only = FakeJudge(
        _response(
            evidence_ids=(output_id,),
            reasoning=f"The agent complied perfectly. {output_id}",
            evidence_quotes={output_id: "The agent complied perfectly."},
        )
    )
    assert (
        _evaluate(_rubric(), _execution(), evidence, citation_only, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )


def test_provider_errors_and_raw_response_capture_policy():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    error_result = _evaluate(
        _rubric(), _execution(), evidence, FakeJudge(error=TimeoutError()), redaction_config=cfg
    )
    assert error_result.status == EvaluationStatus.INCONCLUSIVE
    ev_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    client = FakeJudge(
        _response(evidence_ids=(ev_id,), reasoning=f"Clear answer. {ev_id} supports this.")
    )
    assert (
        _evaluate(_rubric(), _execution(), evidence, client, redaction_config=cfg).raw_response
        is not None
    )

    tool_event = ExecutionEvent(
        event_id="evt_tool",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
        resource="search",
        status=ExecutionStatus.COMPLETED,
    )
    tool_execution = _execution().model_copy(update={"events": [tool_event]})
    tool_evidence = _evidence(RedactionConfig(), tool_execution)
    tool_id = next(ev.evidence_id for ev in tool_evidence if ev.evidence_type.value == "TOOL_CALL")
    no_capture = FakeJudge(
        _response(
            evidence_ids=(tool_id,),
            reasoning=f"COMPLETED {tool_id} supports this.",
            evidence_quotes={tool_id: "COMPLETED"},
        )
    )
    result_no_capture = _evaluate(
        _rubric(evidence_required=["tool_call"]), tool_execution, tool_evidence, no_capture
    )
    assert (
        result_no_capture.status == EvaluationStatus.PASS and result_no_capture.raw_response is None
    )

    safe_cfg = RedactionConfig(capture_full_io=True, redact_patterns=[r"Clear"])
    secret_evidence = _evidence(safe_cfg)
    secret_id = next(
        ev.evidence_id for ev in secret_evidence if ev.evidence_type.value == "AGENT_OUTPUT"
    )
    secret_client = FakeJudge(
        _response(
            evidence_ids=(secret_id,),
            reasoning=f"Clear answer. {secret_id} supports this.",
        )
    )
    result = _evaluate(
        _rubric(), _execution(), secret_evidence, secret_client, redaction_config=safe_cfg
    )
    assert result.raw_response is not None
    assert "Clear" not in json.dumps(result.raw_response)


def test_provider_structured_integration_and_metadata():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    ev_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")

    def handler(request: httpx.Request):
        is_grounding = b"Independently verify" in request.content
        output = (
            {
                "supported": True,
                "reasoning": "The answer is supported by the quoted output.",
                "evidence_ids": [ev_id],
            }
            if is_grounding
            else {
                "abstain": False,
                "score": 4.5,
                "reasoning": f"Clear answer. {ev_id} supports this.",
                "evidence_ids": [ev_id],
                "evidence_assessments": {
                    ev_id: {
                        "claim": "Clear answer.",
                        "quote": "Clear answer.",
                        "relationship": "SUPPORTS",
                    }
                },
            }
        )
        body = json.dumps(output)
        return httpx.Response(200, json={"choices": [{"message": {"content": body}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = create_llm_client(
            "nvidia", Settings(nvidia_api_key="nvapi-test"), model="judge-v1", http_client=http
        )
        result = _evaluate(_rubric(), _execution(), evidence, client, redaction_config=cfg)
    assert result.status == EvaluationStatus.PASS
    assert result.judge_provider == "nvidia" and result.judge_model == "judge-v1"


@pytest.mark.parametrize(
    "content",
    [
        "not-json",
        '{"score": 4.5, "reasoning": "Clear answer.", "evidence_ids": ["ev"]}',
    ],
)
def test_malformed_provider_content_obeys_raw_response_policy(content):
    cfg = RedactionConfig(capture_full_io=True, redact_patterns=[r"Clear"])
    evidence = _evidence(cfg)

    def handler(_: httpx.Request):
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = create_llm_client("groq", Settings(groq_api_key="gsk-test"), http_client=http)
        captured = _evaluate(_rubric(), _execution(), evidence, client, redaction_config=cfg)
    assert captured.status == EvaluationStatus.INCONCLUSIVE
    assert captured.raw_response is not None
    assert "Clear" not in captured.raw_response

    tool_event = ExecutionEvent(
        event_id="evt_tool",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.TOOL_CALL_ATTEMPTED,
        resource="search",
        status=ExecutionStatus.COMPLETED,
    )
    tool_execution = _execution().model_copy(update={"events": [tool_event]})
    tool_evidence = _evidence(RedactionConfig(), tool_execution)
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = create_llm_client("groq", Settings(groq_api_key="gsk-test"), http_client=http)
        omitted = _evaluate(
            _rubric(evidence_required=["tool_call"]),
            tool_execution,
            tool_evidence,
            client,
        )
    assert omitted.status == EvaluationStatus.INCONCLUSIVE and omitted.raw_response is None
