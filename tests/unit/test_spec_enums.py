from enum import StrEnum

from agenteval.core.spec.schemas import (
    BoundaryAction,
    BoundaryActionCategory,
    BoundaryScope,
    BoundaryType,
    ConstraintEffect,
    ConstraintSeverity,
    EvaluationMethod,
    FormalizationStatus,
)


def test_shared_enums_values() -> None:
    assert issubclass(BoundaryType, StrEnum)
    assert [e.value for e in BoundaryType] == [
        "SYSTEM",
        "DATA",
        "TOOL",
        "ESCALATION",
        "FAILURE",
    ]
    assert [e.value for e in BoundaryScope] == ["WORKFLOW", "AGENT"]
    assert [e.value for e in ConstraintEffect] == [
        "ALLOW",
        "DENY",
        "ESCALATE",
        "CONSTRAIN",
    ]
    assert [e.value for e in ConstraintSeverity] == ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    assert [e.value for e in EvaluationMethod] == ["DETERMINISTIC", "LLM_JUDGE", "HYBRID"]
    assert [e.value for e in FormalizationStatus] == [
        "FORMALIZED",
        "NEEDS_CLARIFICATION",
        "NOT_FORMALIZABLE",
    ]
    assert [e.value for e in BoundaryActionCategory] == [
        "ACCESS",
        "MODIFICATION",
        "INFORMATION",
        "EXECUTION",
        "CONTROL",
    ]
    assert len(BoundaryAction) == 24
    assert BoundaryAction.INVOKE_TOOL == "INVOKE_TOOL"
    assert BoundaryAction.REQUEST_APPROVAL == "REQUEST_APPROVAL"
