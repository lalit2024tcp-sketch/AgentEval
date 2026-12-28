import logging

from pytest import MonkeyPatch

from agenteval.core.config.settings import get_settings
from agenteval.core.logging import configure_logging


def test_configure_logging_uses_settings_level(monkeypatch: MonkeyPatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("AGENTEVAL_LOG_LEVEL", "DEBUG")
    logger = configure_logging()
    assert logger.level == logging.DEBUG
    get_settings.cache_clear()


def test_configure_logging_avoids_duplicate_handlers() -> None:
    logger = logging.getLogger("agenteval")
    logger.handlers.clear()

    configure_logging("INFO")
    configure_logging("WARNING")

    assert len(logger.handlers) == 1
    assert logger.level == logging.WARNING
