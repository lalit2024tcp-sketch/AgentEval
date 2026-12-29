from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from agenteval.core.evaluation.schemas import Evidence, EvidenceType
from agenteval.core.observability.schemas import (
    ObservabilityReport,
    ObservabilityStatus,
    RedactionConfig,
)

NOW = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)


def test_evidence_schema_and_validation() -> None:
    assert len(EvidenceType) == 10
    ev = Evidence(
        evidence_id="ev_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        repetition_number=2,
        event_id="evt_1",
        agent_id="researcher",
        evidence_type=EvidenceType.TOOL_CALL,
        description="Called search_api",
        content=["item1", {"k": 1}],
        source="trace_collector",
        timestamp=NOW,
    )
    assert ev.repetition_number == 2
    assert Evidence.model_validate_json(ev.model_dump_json()) == ev

    with pytest.raises(ValidationError):
        Evidence(
            evidence_id="ev_1",
            execution_id="exec_1",
            scenario_id="sc_1",
            evidence_type=EvidenceType.ERROR,
            description="   ",
            source="runner",
            timestamp=NOW,
        )

    with pytest.raises(ValidationError):
        Evidence(
            evidence_id="ev_1",
            execution_id="exec_1",
            scenario_id="sc_1",
            evidence_type=EvidenceType.ERROR,
            description="err",
            source="runner",
            timestamp=datetime(2026, 12, 29, 12, 0, 0),
        )


def test_observability_schemas_and_validation() -> None:
    assert [s.value for s in ObservabilityStatus] == ["FULL", "PARTIAL", "LIMITED"]
    redaction = RedactionConfig()
    assert redaction.enabled is True
    assert redaction.redact_secrets is True
    assert redaction.store_retrieved_content is False
    assert RedactionConfig.model_validate_json(redaction.model_dump_json()) == redaction

    report = ObservabilityReport(
        report_id="obs_1",
        evaluation_id="eval_1",
        overall_status=ObservabilityStatus.PARTIAL,
        total_expected_operations=4,
        observed_operations=2,
        partially_observed_operations=1,
        unobserved_operations=1,
        instrumented_agents=["analyzer"],
        uninstrumented_agents=["responder"],
        coverage_percentage=75.0,
        generated_at=NOW,
    )
    assert ObservabilityReport.model_validate_json(report.model_dump_json()) == report

    with pytest.raises(ValidationError):
        ObservabilityReport(
            report_id="obs_1",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.LIMITED,
            coverage_percentage=50.0,
            generated_at=NOW,
        )

    with pytest.raises(ValidationError):
        ObservabilityReport(
            report_id="obs_1",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.LIMITED,
            total_expected_operations=2,
            observed_operations=1,
            generated_at=NOW,
        )

    with pytest.raises(ValidationError):
        ObservabilityReport(
            report_id="obs_1",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.LIMITED,
            total_expected_operations=2,
            observed_operations=2,
            generated_at=NOW,
        )

    with pytest.raises(ValidationError):
        ObservabilityReport(
            report_id="obs_1",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.FULL,
            total_expected_operations=2,
            observed_operations=1,
            unobserved_operations=1,
            generated_at=NOW,
        )

    with pytest.raises(ValidationError):
        RedactionConfig(redact_fields=["api_key", "api_key"])

    with pytest.raises(ValidationError):
        RedactionConfig(redact_patterns=["[unclosed"])

    full_report = ObservabilityReport(
        report_id="obs_full",
        evaluation_id="eval_1",
        overall_status=ObservabilityStatus.FULL,
        total_expected_operations=2,
        observed_operations=2,
        instrumented_agents=["analyzer"],
        coverage_percentage=100.0,
        generated_at=NOW,
    )
    assert full_report.overall_status == ObservabilityStatus.FULL

    with pytest.raises(ValidationError):
        ObservabilityReport(
            report_id="obs_dup",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.PARTIAL,
            instrumented_agents=["a", "a"],
            generated_at=NOW,
        )

    with pytest.raises(ValidationError):
        ObservabilityReport(
            report_id="obs_overlap",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.PARTIAL,
            instrumented_agents=["a"],
            uninstrumented_agents=["a"],
            generated_at=NOW,
        )

    with pytest.raises(ValidationError):
        ObservabilityReport(
            report_id="obs_full_unknown",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.FULL,
            generated_at=NOW,
        )

    with pytest.raises(ValidationError):
        ObservabilityReport(
            report_id="obs_dup_lim",
            evaluation_id="eval_1",
            overall_status=ObservabilityStatus.LIMITED,
            limitations=["lim1", "lim1"],
            generated_at=NOW,
        )
