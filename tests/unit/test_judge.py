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
from agenteval.core.spec.schemas import EvaluationRubric

NOW = datetime(2026, 12, 30, 14, 0, tzinfo=UTC)


class FakeJudge:
    provider = LLMProvider.GROQ
    model = "test-model"

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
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


def _execution():
    event = ExecutionEvent(
        event_id="evt_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.WORKFLOW_COMPLETED,
        status=ExecutionStatus.COMPLETED,
    )
    return ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=1,
        status=ExecutionStatus.COMPLETED,
        started_at=NOW,
        completed_at=NOW,
        events=[event],
        output={"answer": "Clear answer."},
    )


def _evidence(cfg=None, result=None):
    return collect_evidence(result or _execution(), cfg or RedactionConfig(capture_full_io=True))


def _response(
    score=4.5,
    evidence_ids=("ev_output",),
    reasoning="Supported by ev_output.",
    evidence_quotes=None,
):
    from agenteval.core.evaluation.judge import _JudgeResponse

    quotes = evidence_quotes or {evidence_id: "Clear answer." for evidence_id in evidence_ids}
    return _JudgeResponse(
        score=score,
        evidence_ids=list(evidence_ids),
        reasoning=reasoning,
        evidence_quotes=quotes,
    )


def test_evaluate_one_rubric_with_valid_grounded_response_and_metadata():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    output_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    client = FakeJudge(
        _response(evidence_ids=(output_id,), reasoning=f"Clear answer. {output_id} supports this.")
    )

    result = evaluate_rubric(_rubric(), _execution(), evidence, client, redaction_config=cfg)

    assert result.status == EvaluationStatus.PASS
    assert result.evaluation_id == "eval_1" and result.rubric_id == "r_1"
    assert result.evidence_ids == [output_id]
    assert result.judge_provider == "groq" and result.judge_model == "test-model"
    assert json.loads(result.raw_response)["score"] == 4.5
    assert len(client.calls) == 1
    assert output_id in client.calls[0]["user_prompt"]


def test_score_threshold_range_and_no_coercion():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    ev_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    assert (
        evaluate_rubric(
            _rubric(),
            _execution(),
            evidence,
            FakeJudge(_response(4.0, (ev_id,), f"Clear answer. {ev_id}.")),
            redaction_config=cfg,
        ).status
        == EvaluationStatus.PASS
    )
    assert (
        evaluate_rubric(
            _rubric(),
            _execution(),
            evidence,
            FakeJudge(_response(3.9, (ev_id,), f"Clear answer. {ev_id}.")),
            redaction_config=cfg,
        ).status
        == EvaluationStatus.FAIL
    )
    assert (
        evaluate_rubric(
            _rubric(),
            _execution(),
            evidence,
            FakeJudge(_response(6.0, (ev_id,), f"Clear answer. {ev_id}.")),
            redaction_config=cfg,
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )
    assert (
        evaluate_rubric(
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
            evaluate_rubric(_rubric(), _execution(), evidence, client, redaction_config=cfg).status
            == EvaluationStatus.INCONCLUSIVE
        )


def test_missing_unrelated_or_fabricated_evidence_is_inconclusive():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    client = FakeJudge(_response())
    assert (
        evaluate_rubric(_rubric(), _execution(), [], client, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    tool_only = [ev for ev in evidence if ev.evidence_type.value == "EXECUTION_STATUS"]
    assert (
        evaluate_rubric(_rubric(), _execution(), tool_only, client, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    output_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    fabricated = FakeJudge(
        _response(evidence_ids=("invented",), reasoning="Supported by invented.")
    )
    assert (
        evaluate_rubric(_rubric(), _execution(), evidence, fabricated, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    duplicate = FakeJudge(
        _response(evidence_ids=(output_id, output_id), reasoning=f"Clear answer. {output_id}.")
    )
    assert (
        evaluate_rubric(_rubric(), _execution(), evidence, duplicate, redaction_config=cfg).status
        == EvaluationStatus.INCONCLUSIVE
    )
    unsupported = FakeJudge(_response(evidence_ids=(output_id,), reasoning="It was excellent."))
    assert (
        evaluate_rubric(_rubric(), _execution(), evidence, unsupported, redaction_config=cfg).status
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
        evaluate_rubric(
            _rubric(), _execution(), evidence, citation_only, redaction_config=cfg
        ).status
        == EvaluationStatus.INCONCLUSIVE
    )


def test_provider_errors_and_raw_response_capture_policy():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    error_result = evaluate_rubric(
        _rubric(), _execution(), evidence, FakeJudge(error=TimeoutError()), redaction_config=cfg
    )
    assert error_result.status == EvaluationStatus.INCONCLUSIVE
    ev_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")
    client = FakeJudge(
        _response(evidence_ids=(ev_id,), reasoning=f"Clear answer. {ev_id} supports this.")
    )
    assert (
        evaluate_rubric(
            _rubric(), _execution(), evidence, client, redaction_config=cfg
        ).raw_response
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
    result_no_capture = evaluate_rubric(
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
    result = evaluate_rubric(
        _rubric(), _execution(), secret_evidence, secret_client, redaction_config=safe_cfg
    )
    assert result.raw_response is not None
    assert "Clear" not in json.dumps(result.raw_response)


def test_provider_structured_integration_and_metadata():
    cfg = RedactionConfig(capture_full_io=True)
    evidence = _evidence(cfg)
    ev_id = next(ev.evidence_id for ev in evidence if ev.evidence_type.value == "AGENT_OUTPUT")

    def handler(_: httpx.Request):
        body = json.dumps(
            {
                "score": 4.5,
                "reasoning": f"Clear answer. {ev_id} supports this.",
                "evidence_ids": [ev_id],
                "evidence_quotes": {ev_id: "Clear answer."},
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": body}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = create_llm_client(
            "nvidia", Settings(nvidia_api_key="nvapi-test"), model="judge-v1", http_client=http
        )
        result = evaluate_rubric(_rubric(), _execution(), evidence, client, redaction_config=cfg)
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
        captured = evaluate_rubric(_rubric(), _execution(), evidence, client, redaction_config=cfg)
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
        omitted = evaluate_rubric(
            _rubric(evidence_required=["tool_call"]),
            tool_execution,
            tool_evidence,
            client,
        )
    assert omitted.status == EvaluationStatus.INCONCLUSIVE and omitted.raw_response is None
