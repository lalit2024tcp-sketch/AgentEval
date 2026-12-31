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


def test_generate_structured_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer gsk-test"
        payload = json.loads(request.content.decode())
        assert payload["model"] == "openai/gpt-oss-120b"
        assert payload["response_format"] == {"type": "json_object"}
        system_prompt = payload["messages"][0]["content"]
        assert "response schema" in system_prompt
        assert '"required"' in system_prompt
        assert '"answer"' in system_prompt and '"score"' in system_prompt
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"answer": "ok", "score": 5}'}}
                ]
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


def test_generate_structured_handles_http_and_invalid_responses() -> None:
    settings = Settings(nvidia_api_key=SecretStr("nvapi-test"))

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
