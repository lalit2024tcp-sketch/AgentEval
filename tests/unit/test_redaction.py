from agenteval.core.observability.redaction import apply_capture_policy, redact_value
from agenteval.core.observability.schemas import RedactionConfig


def test_default_redaction_and_common_secrets() -> None:
    payload = {
        "api_key": "secret-val",
        "nested": [{"note": "use sk-1234567890abcdef1234"}],
        "safe": "hello",
    }
    redacted = redact_value(payload)
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["nested"][0]["note"] == "use [REDACTED]"
    assert redacted["safe"] == "hello"


def test_custom_patterns_fields_placeholder_and_disabled() -> None:
    cfg = RedactionConfig(
        redact_patterns=[r"CUST-\d+"],
        redact_fields=["ssn"],
        redaction_placeholder="<MASKED>",
    )
    data = {"ssn": "123-45-6789", "msg": "id=CUST-999"}
    out = redact_value(data, cfg)
    assert out == {"ssn": "<MASKED>", "msg": "id=<MASKED>"}

    disabled = RedactionConfig(enabled=False)
    assert redact_value(data, disabled) == data


def test_capture_policies_preserve_redaction() -> None:
    default_cfg = RedactionConfig()
    assert apply_capture_policy({"api_key": "abc"}) is None
    assert apply_capture_policy("doc text", is_retrieved_content=True) is None

    full_io_cfg = RedactionConfig(capture_full_io=True, store_retrieved_content=True)
    assert apply_capture_policy({"api_key": "abc"}, full_io_cfg) == {"api_key": "[REDACTED]"}
    assert (
        apply_capture_policy("token=secret1234", full_io_cfg, is_retrieved_content=True)
        == "[REDACTED]"
    )
