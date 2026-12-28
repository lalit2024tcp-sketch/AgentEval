import logging

from agenteval.core.config.settings import get_settings

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure and return the root AgentEval logger without duplicate handlers."""
    resolved_level = (level or get_settings().log_level).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)

    logger = logging.getLogger("agenteval")
    logger.setLevel(numeric_level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)

    return logger


def get_logger(name: str = "agenteval") -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)
