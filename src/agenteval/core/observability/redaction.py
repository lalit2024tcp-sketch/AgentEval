from copy import deepcopy
import re
from typing import Any

from agenteval.core.observability.schemas import RedactionConfig

_COMMON_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}"),
    re.compile(r"(?i)(?:api_key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{6,}['\"]?"),
)

_COMMON_SECRET_FIELDS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "password",
        "token",
        "access_token",
        "refresh_token",
        "authorization",
        "private_key",
    }
)


def redact_value(value: Any, config: RedactionConfig | None = None) -> Any:
    """Recursively redact secrets, configured patterns, and configured fields."""
    cfg = config or RedactionConfig()
    if not cfg.enabled:
        return deepcopy(value)

    redact_fields = {f.lower() for f in cfg.redact_fields}
    if cfg.redact_secrets:
        redact_fields |= _COMMON_SECRET_FIELDS

    patterns: list[re.Pattern[str]] = [re.compile(p) for p in cfg.redact_patterns]
    if cfg.redact_secrets:
        patterns.extend(_COMMON_SECRET_PATTERNS)

    def _walk(item: Any) -> Any:
        if isinstance(item, dict):
            return {
                k: (cfg.redaction_placeholder if str(k).lower() in redact_fields else _walk(v))
                for k, v in item.items()
            }
        if isinstance(item, list):
            return [_walk(v) for v in item]
        if isinstance(item, str):
            result = item
            for pat in patterns:
                result = pat.sub(cfg.redaction_placeholder, result)
            return result
        return deepcopy(item)

    return _walk(value)


def apply_capture_policy(
    data: Any,
    config: RedactionConfig | None = None,
    *,
    is_retrieved_content: bool = False,
) -> Any:
    """Apply capture/retention policy and redaction to I/O or retrieved content."""
    cfg = config or RedactionConfig()
    if is_retrieved_content:
        if not cfg.store_retrieved_content:
            return None
        return redact_value(data, cfg)

    if not cfg.capture_full_io:
        return None
    return redact_value(data, cfg)
