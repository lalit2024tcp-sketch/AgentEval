import logging
from collections.abc import Iterator

import pytest
from pytest import MonkeyPatch

from agenteval.core.config.settings import Settings, get_settings
from agenteval.core.logging import configure_logging


@pytest.fixture(autouse=True)
def _restore_logger_state() -> Iterator[None]:
    logger = logging.getLogger("agenteval")
    orig_level = logger.level
    orig_propagate = logger.propagate
    orig_handlers = list(logger.handlers)
    try:
        yield
    finally:
        logger.setLevel(orig_level)
        logger.propagate = orig_propagate
        logger.handlers[:] = orig_handlers
        get_settings.cache_clear()


def test_configure_logging_uses_settings_level(monkeypatch: MonkeyPatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("AGENTEVAL_LOG_LEVEL", "DEBUG")
    logger = configure_logging()
    assert logger.level == logging.DEBUG


def test_configure_logging_avoids_duplicate_handlers() -> None:
    logger = logging.getLogger("agenteval")
    logger.handlers.clear()

    configure_logging("INFO")
    configure_logging("WARNING")

    assert len(logger.handlers) == 1
    assert logger.level == logging.WARNING


def test_invalid_log_level_raises_value_error(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTEVAL_LOG_LEVEL", "INVALID")
    with pytest.raises(ValueError, match="Unsupported log level"):
        Settings()
