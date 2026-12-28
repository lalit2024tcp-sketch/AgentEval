import logging

from agenteval.core.config.settings import get_settings

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure and return the root AgentEval logger without duplicate handlers."""
    resolved_level = (level or get_settings().log_level).strip().upper()
    levels = logging.getLevelNamesMapping()
    if resolved_level not in levels:
        raise ValueError(f"Unsupported log level: {resolved_level!r}")

    logger = logging.getLogger("agenteval")
    logger.setLevel(levels[resolved_level])
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)

    return logger


def get_logger(name: str = "agenteval") -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)
