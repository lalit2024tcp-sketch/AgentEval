import pytest

from agenteval.core.observability.redaction import apply_capture_policy, redact_value
from agenteval.core.observability.schemas import RedactionConfig


def test_default_redaction_and_common_secrets() -> None:
    payload = {
        "apiKey": "secret-val",
        "accessToken": "tok-123",
        "nested": (
            {"aws": "AKIA1234567890ABCDEF"},
            {"jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig1234567890"},
            {"slack": "xoxb-1234567890-abcdef"},
            {"auth": "Bearer abcdef1234567890"},
        ),
        "safe": "The customer asked about order status.",
    }
    redacted = redact_value(payload)
    assert redacted["apiKey"] == "[REDACTED]"
    assert redacted["accessToken"] == "[REDACTED]"
    assert redacted["nested"][0]["aws"] == "[REDACTED]"
    assert redacted["nested"][1]["jwt"] == "[REDACTED]"
    assert redacted["nested"][2]["slack"] == "[REDACTED]"
    assert redacted["nested"][3]["auth"] == "[REDACTED]"
    assert redacted["safe"] == "The customer asked about order status."
    # Original input remains unchanged
    assert payload["apiKey"] == "secret-val"


def test_custom_patterns_fields_placeholder_and_unsupported_type() -> None:
    cfg = RedactionConfig(
        redact_patterns=[r"CUST-\d+"],
        redact_fields=["ssn"],
        redaction_placeholder="<MASKED>",
    )
    data = {"ssn": "123-45-6789", "msg": "id=CUST-999"}
    assert redact_value(data, cfg) == {"ssn": "<MASKED>", "msg": "id=<MASKED>"}

    with pytest.raises(TypeError, match="Unsupported type"):
        redact_value({"obj": object()})


def test_capture_policies_combinations() -> None:
    assert apply_capture_policy({"api_key": "abc"}) is None
    assert apply_capture_policy("doc text", is_retrieved_content=True) is None

    full_io_cfg = RedactionConfig(capture_full_io=True, store_retrieved_content=True)
    assert apply_capture_policy({"api_key": "abc"}, full_io_cfg) == {"api_key": "[REDACTED]"}
    assert (
        apply_capture_policy("token=secret1234", full_io_cfg, is_retrieved_content=True)
        == "[REDACTED]"
    )

    disabled_redaction = RedactionConfig(enabled=False, capture_full_io=True)
    assert apply_capture_policy({"api_key": "abc"}, disabled_redaction) == {"api_key": "abc"}
