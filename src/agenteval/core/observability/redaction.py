from copy import deepcopy
import re
from typing import Any

from agenteval.core.observability.schemas import RedactionConfig

_COMMON_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._-]{16,}"),
    re.compile(r"(?i)Basic\s+[A-Za-z0-9+/=]{12,}"),
    re.compile(
        r"(?i)(?:aws_secret_access_key|api_key|apikey|secret_key|secret|password|passwd|token|access_token|refresh_token)"
        r"\s*[:=]\s*['\"]?[^\s'\"]{6,}['\"]?"
    ),
)

_COMMON_SECRET_FIELDS: frozenset[str] = frozenset(
    {
        "apikey",
        "secret",
        "secretkey",
        "password",
        "passwd",
        "token",
        "accesstoken",
        "refreshtoken",
        "authorization",
        "privatekey",
        "awssecretaccesskey",
    }
)


def _normalize_field_name(name: str) -> str:
    return re.sub(r"[_-]+", "", name.lower())


def redact_value(value: Any, config: RedactionConfig | None = None) -> Any:
    """Recursively redact secrets, configured patterns, and configured fields.

    Supports JSON-compatible values (``dict``, ``list``, ``str``, ``int``, ``float``,
    ``bool``, ``None``) plus ``tuple`` and ``set``; raises ``TypeError`` for
    unsupported object types rather than silently skipping them.

    Limitations:
    - Heuristic regexes cover common secret formats (AWS, JWT, Slack, OpenAI/Groq/GitHub/Google
      keys, Bearer/Basic auth, and key=value assignments) and cannot guarantee detection of
      arbitrary high-entropy strings.
    - Execution integration is deferred to the persistence/evidence-extraction boundary.
    """
    cfg = config or RedactionConfig()
    if not cfg.enabled:
        return deepcopy(value)

    redact_fields = {_normalize_field_name(f) for f in cfg.redact_fields}
    if cfg.redact_secrets:
        redact_fields |= _COMMON_SECRET_FIELDS

    patterns: list[re.Pattern[str]] = [re.compile(p) for p in cfg.redact_patterns]
    if cfg.redact_secrets:
        patterns.extend(_COMMON_SECRET_PATTERNS)

    def _walk(item: Any) -> Any:
        if isinstance(item, dict):
            return {
                k: (
                    cfg.redaction_placeholder
                    if _normalize_field_name(str(k)) in redact_fields
                    else _walk(v)
                )
                for k, v in item.items()
            }
        if isinstance(item, list):
            return [_walk(v) for v in item]
        if isinstance(item, tuple):
            return tuple(_walk(v) for v in item)
        if isinstance(item, set):
            return {_walk(v) for v in item}
        if isinstance(item, str):
            result = item
            for pat in patterns:
                result = pat.sub(cfg.redaction_placeholder, result)
            return result
        if item is None or isinstance(item, (bool, int, float)):
            return item
        raise TypeError(f"Unsupported type for redaction: {type(item).__name__}")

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
