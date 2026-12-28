from pytest import MonkeyPatch

from agenteval.core.config.settings import Settings, get_settings


def test_settings_loads_prefixed_env(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTEVAL_GROQ_API_KEY", "gsk-test-123")
    settings = Settings()
    assert settings.groq_api_key is not None
    assert settings.groq_api_key.get_secret_value() == "gsk-test-123"


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second
    get_settings.cache_clear()
