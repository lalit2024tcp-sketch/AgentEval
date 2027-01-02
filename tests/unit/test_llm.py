import json

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from agenteval.core.config.settings import Settings
from agenteval.core.exceptions import ConfigurationError, IntegrationError
from agenteval.core.llm import LLMProvider, create_llm_client


class _SampleOutput(BaseModel):
    answer: str
    score: int


class _NamedFields(BaseModel):
    title: str
    description: str


class _NestedOutput(BaseModel):
    details: _NamedFields


def _mock_client(handler: object) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]


def test_create_llm_client_supports_groq_and_nvidia() -> None:
    settings = Settings(
        groq_api_key=SecretStr("gsk-test"),
        nvidia_api_key=SecretStr("nvapi-test"),
    )

    groq_client = create_llm_client("groq", settings)
    nvidia_client = create_llm_client(LLMProvider.NVIDIA, settings)

    assert groq_client.provider == LLMProvider.GROQ
    assert "groq.com" in groq_client.endpoint
    assert nvidia_client.provider == LLMProvider.NVIDIA
    assert "nvidia.com" in nvidia_client.endpoint


def test_create_llm_client_rejects_missing_key_or_unknown_provider() -> None:
    empty_settings = Settings(groq_api_key=None, nvidia_api_key=None)

    with pytest.raises(ConfigurationError, match="Missing API key"):
        create_llm_client(LLMProvider.GROQ, empty_settings)

    with pytest.raises(ConfigurationError, match="Unsupported LLM provider"):
        create_llm_client("openai", empty_settings)


def test_generate_structured_success(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="agenteval.core.llm")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer gsk-test"
        payload = json.loads(request.content.decode())
        assert payload["model"] == "openai/gpt-oss-120b"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["max_completion_tokens"] == 2048
        system_prompt = payload["messages"][0]["content"]
        assert "response schema" in system_prompt
        assert '"required"' in system_prompt
        assert '"answer"' in system_prompt and '"score"' in system_prompt
        assert '"title"' not in system_prompt and '"description"' not in system_prompt
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-remaining-tokens": "7000",
                "x-ratelimit-reset-tokens": "30s",
            },
            json={
                "choices": [
                    {"message": {"content": '{"answer": "ok", "score": 5}'}}
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 6, "total_tokens": 46},
            },
        )

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with _mock_client(handler) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        result = client.generate_structured(
            system_prompt="Return JSON.",
            user_prompt="Check status.",
            response_model=_SampleOutput,
        )

    assert result == _SampleOutput(answer="ok", score=5)
    assert "stage=_SampleOutput" in caplog.text
    assert "prompt_tokens=40" in caplog.text and "total_tokens=46" in caplog.text
    assert "Check status." not in caplog.text and "gsk-test" not in caplog.text


def test_groq_waits_for_token_budget_before_next_request(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    waits: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        headers = (
            {"x-ratelimit-remaining-tokens": "50", "x-ratelimit-reset-tokens": "1.5s"}
            if calls == 1
            else {}
        )
        return httpx.Response(
            200,
            headers=headers,
            json={"choices": [{"message": {"content": '{"answer":"ok","score":1}'}}]},
        )

    monkeypatch.setattr("agenteval.core.llm.time.sleep", waits.append)
    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with _mock_client(handler) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        for _ in range(2):
            client.generate_structured(
                system_prompt="sys",
                user_prompt="usr",
                response_model=_SampleOutput,
            )

    assert calls == 2
    assert waits == [1.75]


def test_groq_paces_after_429_using_error_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    waits: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "6"},
                json={"error": "rate limit"},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer":"ok","score":1}'}}]},
        )

    monkeypatch.setattr("agenteval.core.llm.time.sleep", waits.append)
    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with _mock_client(handler) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        client.generate_structured(
            system_prompt="sys", user_prompt="usr", response_model=_SampleOutput
        )

    assert calls == 2
    assert waits == [6.25]


@pytest.mark.parametrize(
    ("error_headers", "expected_wait"),
    [
        ({}, 60.25),
        ({"x-ratelimit-remaining-tokens": "bad", "x-ratelimit-reset-tokens": "bad"}, 60.25),
        ({"x-ratelimit-remaining-tokens": "7000"}, 60.25),
        ({"x-ratelimit-reset-tokens": "3s"}, 3.25),
    ],
)
def test_groq_discards_stale_rate_limit_state_after_429(
    monkeypatch: pytest.MonkeyPatch,
    error_headers: dict[str, str],
    expected_wait: float,
) -> None:
    calls = 0
    waits: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                headers={
                    "x-ratelimit-remaining-tokens": "7000",
                    "x-ratelimit-reset-tokens": "30s",
                },
                json={"choices": [{"message": {"content": '{"answer":"ok","score":1}'}}]},
            )
        if calls == 2:
            return httpx.Response(
                429,
                headers=error_headers,
                json={"error": "rate limit"},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer":"ok","score":1}'}}]},
        )

    monkeypatch.setattr("agenteval.core.llm.time.sleep", waits.append)
    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with _mock_client(handler) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        client.generate_structured(
            system_prompt="sys", user_prompt="usr", response_model=_SampleOutput
        )
        client.generate_structured(
            system_prompt="sys", user_prompt="usr", response_model=_SampleOutput
        )

    assert calls == 3
    assert waits == [expected_wait]


def test_groq_pacing_uses_actual_prompt_usage_and_safety_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    waits: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        headers = (
            {"x-ratelimit-remaining-tokens": "6000", "x-ratelimit-reset-tokens": "2s"}
            if calls == 1
            else {}
        )
        usage = {"prompt_tokens": 4000, "completion_tokens": 10, "total_tokens": 4010}
        return httpx.Response(
            200,
            headers=headers,
            json={
                "choices": [{"message": {"content": '{"answer":"ok","score":1}'}}],
                "usage": usage,
            },
        )

    monkeypatch.setattr("agenteval.core.llm.time.sleep", waits.append)
    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with _mock_client(handler) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        for _ in range(2):
            client.generate_structured(
                system_prompt="sys",
                user_prompt="usr",
                response_model=_SampleOutput,
            )

    assert calls == 2
    assert waits == [2.25]


def test_schema_compaction_preserves_title_and_description_fields() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        system_prompt = json.loads(request.content)["messages"][0]["content"]
        schema = json.loads(system_prompt.rsplit("\n", 1)[1])
        properties = schema["$defs"]["_NamedFields"]["properties"]
        assert properties["title"] == {"type": "string"}
        assert properties["description"] == {"type": "string"}
        assert schema["$defs"]["_NamedFields"]["required"] == ["title", "description"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"details":{"title":"t","description":"d"}}'}}
                ]
            },
        )

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with _mock_client(handler) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        result = client.generate_structured(
            system_prompt="Return JSON.",
            user_prompt="Check fields.",
            response_model=_NestedOutput,
        )

    assert result == _NestedOutput(details=_NamedFields(title="t", description="d"))


@pytest.mark.parametrize("reset_header", [None, "unknown"])
def test_groq_uses_conservative_wait_without_valid_reset_header(
    monkeypatch: pytest.MonkeyPatch, reset_header: str | None
) -> None:
    calls = 0
    waits: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        headers = {"x-ratelimit-remaining-tokens": "50"}
        if reset_header is not None:
            headers["x-ratelimit-reset-tokens"] = reset_header
        return httpx.Response(
            200,
            headers=headers,
            json={"choices": [{"message": {"content": '{"answer":"ok","score":1}'}}]},
        )

    monkeypatch.setattr("agenteval.core.llm.time.sleep", waits.append)
    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with _mock_client(handler) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        for _ in range(2):
            client.generate_structured(
                system_prompt="sys",
                user_prompt="usr",
                response_model=_SampleOutput,
            )

    assert calls == 2
    assert waits == [60.25]


def test_generate_structured_handles_http_and_invalid_responses() -> None:
    settings = Settings(nvidia_api_key=SecretStr("nvapi-test"))

    def success_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        assert payload["max_tokens"] == 8192
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer":"ok","score":1}'}}]},
        )

    with _mock_client(success_handler) as http_client:
        client = create_llm_client(LLMProvider.NVIDIA, settings, http_client=http_client)
        result = client.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=_SampleOutput,
        )
    assert result == _SampleOutput(answer="ok", score=1)

    def error_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "unavailable"})

    with _mock_client(error_handler) as http_client:
        client = create_llm_client(LLMProvider.NVIDIA, settings, http_client=http_client)
        with pytest.raises(IntegrationError, match="HTTP 503"):
            client.generate_structured(
                system_prompt="sys",
                user_prompt="usr",
                response_model=_SampleOutput,
            )

    def bad_json_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not-json"}}]},
        )

    with _mock_client(bad_json_handler) as http_client:
        client = create_llm_client(LLMProvider.NVIDIA, settings, http_client=http_client)
        with pytest.raises(IntegrationError, match="Invalid structured response"):
            client.generate_structured(
                system_prompt="sys",
                user_prompt="usr",
                response_model=_SampleOutput,
            )


def test_generate_structured_rejects_schema_mismatch() -> None:
    settings = Settings(groq_api_key=SecretStr("gsk-test"))

    def invalid_schema_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer": "ok"}'}}]},
        )

    with _mock_client(invalid_schema_handler) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        with pytest.raises(IntegrationError, match="Invalid structured response"):
            client.generate_structured(
                system_prompt="sys",
                user_prompt="usr",
                response_model=_SampleOutput,
            )
