import json
import re
import time
from enum import StrEnum
from typing import TypeVar

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from agenteval.core.config.settings import Settings, get_settings
from agenteval.core.exceptions import ConfigurationError, IntegrationError

T = TypeVar("T", bound=BaseModel)


class LLMProvider(StrEnum):
    GROQ = "groq"
    NVIDIA = "nvidia"


_PROVIDER_DEFAULTS: dict[LLMProvider, tuple[str, str]] = {
    LLMProvider.GROQ: (
        "https://api.groq.com/openai/v1/chat/completions",
        "openai/gpt-oss-120b",
    ),
    LLMProvider.NVIDIA: (
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "meta/llama-3.3-70b-instruct",
    ),
}


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _compact_schema(value: object, *, schema_map: bool = False) -> object:
    if isinstance(value, dict):
        return {
            key: _compact_schema(
                item,
                schema_map=key
                in {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"},
            )
            for key, item in value.items()
            if schema_map or key not in {"title", "description"}
        }
    if isinstance(value, list):
        return [_compact_schema(item) for item in value]
    return value


def _duration_seconds(value: str | None) -> float | None:
    if not value:
        return None
    units = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value.lower())
    normalized = re.sub(r"\s+", "", value.lower())
    if not parts or "".join(amount + unit for amount, unit in parts) != normalized:
        return None
    return sum(float(amount) * units[unit] for amount, unit in parts)


class LLMClient:
    """Minimal OpenAI-compatible client for Groq and NVIDIA structured outputs."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        api_key: str | SecretStr,
        model: str | None = None,
        timeout: float = 30.0,
        max_completion_tokens: int = 2048,
        http_client: httpx.Client | None = None,
    ) -> None:
        endpoint, default_model = _PROVIDER_DEFAULTS[provider]
        secret = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        if not secret.strip():
            raise ConfigurationError(f"Missing API key for LLM provider {provider.value!r}.")
        self.provider = provider
        self.endpoint = endpoint
        self.model = model or default_model
        self._api_key = secret.strip()
        self._timeout = timeout
        self._max_completion_tokens = max_completion_tokens
        self._http_client = http_client
        self._remaining_tokens: int | None = None
        self._reset_tokens_seconds: float | None = None

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> T:
        """Send prompts and validate the JSON response against response_model."""
        result, _ = self.generate_structured_with_raw(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            temperature=temperature,
        )
        return result

    def generate_structured_with_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> tuple[T, str]:
        """Return a validated structured response and its original provider content."""
        schema = json.dumps(
            _compact_schema(response_model.model_json_schema()),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        system_prompt = (
            f"{system_prompt.rstrip()}\n\n"
            "Follow this JSON response schema, including every required field:\n"
            f"{schema}"
        )
        estimated_tokens = (
            (len(system_prompt) + len(user_prompt)) // 4 + self._max_completion_tokens
        )
        if (
            self.provider == LLMProvider.GROQ
            and self._remaining_tokens is not None
            and estimated_tokens > self._remaining_tokens
        ):
            wait_seconds = self._reset_tokens_seconds
            time.sleep((wait_seconds if wait_seconds is not None else 60.0) + 0.25)
            self._remaining_tokens = None
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "max_completion_tokens": self._max_completion_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    self.endpoint, json=payload, headers=headers, timeout=self._timeout
                )
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(self.endpoint, json=payload, headers=headers)
            if self.provider == LLMProvider.GROQ:
                remaining = response.headers.get("x-ratelimit-remaining-tokens")
                if remaining is not None:
                    try:
                        self._remaining_tokens = int(remaining)
                    except ValueError:
                        self._remaining_tokens = None
                    self._reset_tokens_seconds = _duration_seconds(
                        response.headers.get("x-ratelimit-reset-tokens")
                    )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise IntegrationError(
                f"LLM provider {self.provider.value!r} returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.HTTPError as exc:
            raise IntegrationError(
                f"LLM provider {self.provider.value!r} request failed: {exc}"
            ) from exc

        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("Message content must be a string.")
            parsed = json.loads(_strip_code_fences(content))
            return response_model.model_validate(parsed), content
        except (ValueError, KeyError, IndexError, TypeError, ValidationError) as exc:
            raise IntegrationError(
                f"Invalid structured response from LLM provider {self.provider.value!r}: {exc}",
                raw_response=content if "content" in locals() else None,
            ) from exc


def create_llm_client(
    provider: LLMProvider | str,
    settings: Settings | None = None,
    *,
    model: str | None = None,
    timeout: float = 30.0,
    http_client: httpx.Client | None = None,
) -> LLMClient:
    """Create an LLMClient for the configured Groq or NVIDIA provider."""
    try:
        resolved_provider = LLMProvider(provider)
    except ValueError as exc:
        raise ConfigurationError(f"Unsupported LLM provider: {provider!r}") from exc

    active_settings = settings or get_settings()
    api_key = (
        active_settings.groq_api_key
        if resolved_provider == LLMProvider.GROQ
        else active_settings.nvidia_api_key
    )
    if api_key is None:
        raise ConfigurationError(f"Missing API key for LLM provider {resolved_provider.value!r}.")
    return LLMClient(
        provider=resolved_provider,
        api_key=api_key,
        model=model,
        timeout=timeout,
        http_client=http_client,
    )
