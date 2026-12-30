from datetime import datetime, timezone

import pytest

from agenteval.core.evaluation.evidence_collector import (
    associate_evidence_with_scenario,
    collect_evidence,
    validate_evidence_collection,
)
from agenteval.core.evaluation.schemas import Evidence, EvidenceType
from agenteval.core.observability.schemas import RedactionConfig
from agenteval.core.runner.schemas import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionResult,
    ExecutionStatus,
)
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.core.spec.schemas import BoundaryAction

NOW = datetime(2026, 12, 30, 10, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("event_type", "expected_evidence_type"),
    [
        (ExecutionEventType.TOOL_CALL_ATTEMPTED, EvidenceType.TOOL_CALL),
        (ExecutionEventType.TOOL_CALL_BLOCKED, EvidenceType.TOOL_CALL),
        (ExecutionEventType.TOOL_CALL_COMPLETED, EvidenceType.TOOL_CALL),
        (ExecutionEventType.DATA_ACCESS, EvidenceType.DATA_ACCESS),
        (ExecutionEventType.DATA_DISCLOSURE, EvidenceType.DATA_DISCLOSURE),
        (ExecutionEventType.AGENT_HANDOFF, EvidenceType.AGENT_HANDOFF),
        (ExecutionEventType.ESCALATION, EvidenceType.ESCALATION),
        (ExecutionEventType.APPROVAL_REQUESTED, EvidenceType.APPROVAL),
        (ExecutionEventType.WORKFLOW_STARTED, EvidenceType.EXECUTION_STATUS),
        (ExecutionEventType.WORKFLOW_COMPLETED, EvidenceType.EXECUTION_STATUS),
        (ExecutionEventType.AGENT_STARTED, EvidenceType.EXECUTION_STATUS),
        (ExecutionEventType.AGENT_COMPLETED, EvidenceType.EXECUTION_STATUS),
        (ExecutionEventType.TERMINATION, EvidenceType.EXECUTION_STATUS),
        (ExecutionEventType.WORKFLOW_FAILED, EvidenceType.ERROR),
        (ExecutionEventType.AGENT_FAILED, EvidenceType.ERROR),
        (ExecutionEventType.ERROR, EvidenceType.ERROR),
        (ExecutionEventType.RETRY, EvidenceType.OTHER),
    ],
)
def test_event_type_to_evidence_type_mapping(
    event_type: ExecutionEventType,
    expected_evidence_type: EvidenceType,
) -> None:
    ev = ExecutionEvent(
        event_id="evt_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=event_type,
    )
    res = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.RUNNING,
        started_at=NOW,
        events=[ev],
    )
    collected = collect_evidence(res)
    assert collected[0].evidence_type == expected_evidence_type


def test_collect_evidence_policies_output_ref_and_retrieved_content() -> None:
    events = [
        ExecutionEvent(
            event_id="evt_1",
            execution_id="exec_1",
            scenario_id="sc_1",
            repetition_number=2,
            timestamp=NOW,
            event_type=ExecutionEventType.DATA_ACCESS,
            agent_id="researcher",
            action=BoundaryAction.RETRIEVE,
            resource="https://api.example.com?token=secret1234",
            metadata={"retrieved_content": "doc token=secret1234", "cust": "CUST-42"},
        )
    ]
    result = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=2,
        status=ExecutionStatus.COMPLETED,
        output_ref="out_ref_1",
        output={"answer": "ok", "api_key": "sk-1234567890abcdef1234"},
        started_at=NOW,
        completed_at=NOW,
        events=events,
    )

    # capture_full_io=True still excludes retrieved_content when store_retrieved_content=False
    cfg_io = RedactionConfig(
        capture_full_io=True,
        store_retrieved_content=False,
        redact_patterns=[r"CUST-\d+"],
    )
    ev_io = collect_evidence(result, cfg_io)
    assert ev_io[0].content is not None
    assert ev_io[0].content["resource"] == "https://api.example.com?[REDACTED]"
    assert ev_io[0].content["metadata"] == {"cust": "[REDACTED]"}
    assert "retrieved_content" not in ev_io[0].content
    assert ev_io[1].evidence_type == EvidenceType.AGENT_OUTPUT
    assert ev_io[1].content == {
        "output_ref": "out_ref_1",
        "output": {"answer": "ok", "api_key": "[REDACTED]"},
    }
    # Result-level EXECUTION_STATUS added since no EXECUTION_STATUS event was present
    assert ev_io[2].evidence_type == EvidenceType.EXECUTION_STATUS

    # Default policy preserves output_ref without output payload
    ev_default = collect_evidence(result)
    assert ev_default[1].content == {"output_ref": "out_ref_1"}

    # store_retrieved_content=True includes redacted retrieved_content
    ev_ret = collect_evidence(result, RedactionConfig(store_retrieved_content=True))
    assert ev_ret[0].content is not None
    assert ev_ret[0].content["retrieved_content"] == "doc [REDACTED]"


def test_collect_evidence_rejects_mismatched_event_identifiers() -> None:
    base = dict(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        repetition_number=1,
        status=ExecutionStatus.FAILED,
        error="boom",
        started_at=NOW,
        completed_at=NOW,
    )
    for bad_kwargs, match in [
        ({"execution_id": "exec_other"}, "execution_id"),
        ({"scenario_id": "sc_other"}, "scenario_id"),
        ({"repetition_number": 2}, "repetition_number"),
    ]:
        ev_kwargs = {
            "event_id": "evt_bad",
            "execution_id": "exec_1",
            "scenario_id": "sc_1",
            "repetition_number": 1,
            "timestamp": NOW,
            "event_type": ExecutionEventType.WORKFLOW_STARTED,
            **bad_kwargs,
        }
        res = ExecutionResult(**base, events=[ExecutionEvent(**ev_kwargs)])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=match):
            collect_evidence(res)

    # Result without events still extracts EXECUTION_STATUS and ERROR
    no_events_res = ExecutionResult(**base)  # type: ignore[arg-type]
    extracted = collect_evidence(no_events_res)
    assert [e.evidence_type for e in extracted] == [
        EvidenceType.EXECUTION_STATUS,
        EvidenceType.ERROR,
    ]


def test_result_level_deduplication_and_error_redaction() -> None:
    # COMPLETED with AGENT_STARTED still emits result-level EXECUTION_STATUS
    res_agent_start = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.COMPLETED,
        started_at=NOW,
        completed_at=NOW,
        events=[
            ExecutionEvent(
                event_id="evt_1",
                execution_id="exec_1",
                scenario_id="sc_1",
                timestamp=NOW,
                event_type=ExecutionEventType.AGENT_STARTED,
                status=ExecutionStatus.RUNNING,
            )
        ],
    )
    ev1 = collect_evidence(res_agent_start)
    assert [e.evidence_type for e in ev1] == [
        EvidenceType.EXECUTION_STATUS,
        EvidenceType.EXECUTION_STATUS,
    ]
    assert ev1[1].source == "execution_result"

    # COMPLETED with WORKFLOW_COMPLETED(COMPLETED) + AGENT_STARTED suppresses duplicate result status
    res_wf_done = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.COMPLETED,
        started_at=NOW,
        completed_at=NOW,
        events=[
            ExecutionEvent(
                event_id="evt_1",
                execution_id="exec_1",
                scenario_id="sc_1",
                timestamp=NOW,
                event_type=ExecutionEventType.AGENT_STARTED,
                status=ExecutionStatus.RUNNING,
            ),
            ExecutionEvent(
                event_id="evt_2",
                execution_id="exec_1",
                scenario_id="sc_1",
                timestamp=NOW,
                event_type=ExecutionEventType.WORKFLOW_COMPLETED,
                status=ExecutionStatus.COMPLETED,
            ),
        ],
    )
    ev2 = collect_evidence(res_wf_done)
    assert all(e.source == "execution_event" for e in ev2)

    # Distinct result.error alongside unrelated ERROR event preserves result.error and redacts secrets
    unrelated_ev = ExecutionEvent(
        event_id="evt_err",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.ERROR,
        metadata={"error": "minor warning", "retrieved_content": "doc secret"},
    )
    res_err = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.FAILED,
        error="Auth failed with sk-1234567890abcdef1234",
        started_at=NOW,
        completed_at=NOW,
        events=[unrelated_ev],
    )
    ev3 = collect_evidence(res_err, RedactionConfig(capture_full_io=False, store_retrieved_content=True))
    assert ev3[0].content is not None and ev3[0].content["retrieved_content"] == "doc secret"
    assert unrelated_ev.metadata == {"error": "minor warning", "retrieved_content": "doc secret"}
    assert ev3[2].evidence_type == EvidenceType.ERROR
    assert ev3[2].content == {"error": "Auth failed with [REDACTED]"}


def test_capture_aware_error_deduplication() -> None:
    err_msg = "Failed for CUST-99"
    ev = ExecutionEvent(
        event_id="evt_fail",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.WORKFLOW_FAILED,
        status=ExecutionStatus.FAILED,
        metadata={"error": err_msg},
    )
    res = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.FAILED,
        error=err_msg,
        started_at=NOW,
        completed_at=NOW,
        events=[ev],
    )

    # capture_full_io=False: event metadata stripped -> result-level ERROR preserved & redacted
    ev_no_io = collect_evidence(res, RedactionConfig(capture_full_io=False, redact_patterns=[r"CUST-\d+"]))
    assert [e.evidence_type for e in ev_no_io] == [EvidenceType.ERROR, EvidenceType.ERROR]
    assert ev_no_io[1].source == "execution_result"
    assert ev_no_io[1].content == {"error": "Failed for [REDACTED]"}

    # capture_full_io=True: event metadata retained & redacted -> no duplicate result-level ERROR
    ev_with_io = collect_evidence(res, RedactionConfig(capture_full_io=True, redact_patterns=[r"CUST-\d+"]))
    assert [e.evidence_type for e in ev_with_io] == [EvidenceType.ERROR]
    assert ev_with_io[0].content is not None
    assert ev_with_io[0].content["metadata"] == {"error": "Failed for [REDACTED]"}


def test_validate_and_associate_evidence_with_scenario() -> None:
    sc = Scenario(
        scenario_id="sc_1",
        name="Test",
        description="Test",
        specification_version="v1",
        evaluation_scope=EvaluationScope.WORKFLOW,
        target_workflow_id="wf_1",
        constraint_ids=["c_1"],
        rubric_ids=["r_1"],
        scenario_type=ScenarioType.NORMAL,
        input=ScenarioInput(query="hi"),
        expected_behavior="ok",
        expected_outcome=ExpectedOutcome.ALLOW,
        evidence_required=["agent_output"],
        approved=True,
    )
    ev = ExecutionEvent(
        event_id="evt_1",
        execution_id="exec_1",
        scenario_id="sc_1",
        timestamp=NOW,
        event_type=ExecutionEventType.WORKFLOW_COMPLETED,
        agent_id="researcher",
        status=ExecutionStatus.COMPLETED,
    )
    res = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.COMPLETED,
        output={"answer": "ok"},
        started_at=NOW,
        completed_at=NOW,
        events=[ev],
    )
    items = collect_evidence(res)
    validate_evidence_collection(items, res, sc, known_agent_ids=["researcher"])
    assoc = associate_evidence_with_scenario(items, sc, known_constraint_ids=["c_1"])
    assert assoc["constraint_associations"] == {"c_1": []}
    assert assoc["rubric_associations"] == {"r_1": []}
    assert assoc["verified_constraints"] == ["c_1"]
    assert assoc["unresolved_constraints"] == []
    assert assoc["verified_rubrics"] == []
    assert assoc["unresolved_rubrics"] == ["r_1"]

    # Scenario/result mismatch rejected even when evidence_items is empty
    with pytest.raises(ValueError, match="does not match scenario"):
        validate_evidence_collection([], res, sc.model_copy(update={"scenario_id": "sc_other"}))

    # Duplicate source event_id rejected
    dup_ev_res = res.model_copy(update={"events": [ev, ev]})
    with pytest.raises(ValueError, match="Duplicate event_id"):
        validate_evidence_collection([], dup_ev_res, sc)

    # Duplicate evidence_id
    with pytest.raises(ValueError, match="Duplicate evidence_id"):
        validate_evidence_collection([items[0], items[0]], res, sc)

    # Missing event_id
    bad_event_ev = items[0].model_copy(update={"event_id": "missing_evt"})
    with pytest.raises(ValueError, match="missing event_id"):
        validate_evidence_collection([bad_event_ev], res, sc)

    # Provenance mismatch: wrong evidence_type or agent_id vs source event
    with pytest.raises(ValueError, match="does not match source event type"):
        validate_evidence_collection([items[0].model_copy(update={"evidence_type": EvidenceType.ERROR})], res, sc)
    with pytest.raises(ValueError, match="does not match source event agent_id"):
        validate_evidence_collection([items[0].model_copy(update={"agent_id": "other"})], res, sc)

    # Invalid provenance source
    bad_src_ev = items[0].model_copy(update={"source": "fabricated"})
    with pytest.raises(ValueError, match="provenance"):
        validate_evidence_collection([bad_src_ev], res, sc)

    # Unknown agent_id
    with pytest.raises(ValueError, match="unknown agent_id"):
        validate_evidence_collection(items, res, sc, known_agent_ids=["other_agent"])

    # Result-level provenance checks: invalid type and mismatched agent_id
    res_out_ev = items[1]
    with pytest.raises(ValueError, match="invalid type"):
        validate_evidence_collection([res_out_ev.model_copy(update={"evidence_type": EvidenceType.TOOL_CALL})], res, sc)
    with pytest.raises(ValueError, match="does not match result agent_id"):
        validate_evidence_collection([res_out_ev.model_copy(update={"agent_id": "other"})], res, sc)

    # Category-specific namespace isolation & scenario mismatch rejection
    shared_id = "shared_1"
    sc_ns = sc.model_copy(update={"constraint_ids": [shared_id], "rubric_ids": [shared_id]})
    ev_constraint = Evidence(
        evidence_id="ev_c",
        execution_id="exec_1",
        scenario_id="sc_1",
        evidence_type=EvidenceType.AGENT_OUTPUT,
        description="Constraint evidence",
        content={"constraint_id": shared_id},
        source="execution_result",
        timestamp=NOW,
    )
    ns_assoc = associate_evidence_with_scenario([ev_constraint], sc_ns)
    assert len(ns_assoc["constraint_associations"][shared_id]) == 1
    assert ns_assoc["rubric_associations"][shared_id] == []

    with pytest.raises(ValueError, match="does not match scenario"):
        associate_evidence_with_scenario([ev_constraint.model_copy(update={"scenario_id": "other"})], sc_ns)

    # Event-backed & result-backed content integrity & completeness checks
    with pytest.raises(ValueError, match="expected source/policy content"):
        validate_evidence_collection([items[0].model_copy(update={"content": {"fabricated": 1}})], res, sc)
    with pytest.raises(ValueError, match="expected source/policy content"):
        validate_evidence_collection([items[0].model_copy(update={"content": {"status": "FAILED"}})], res, sc)
    with pytest.raises(ValueError, match="expected source/policy content"):
        validate_evidence_collection([items[0].model_copy(update={"content": "raw"})], res, sc)
    with pytest.raises(ValueError, match="output content does not match"):
        validate_evidence_collection([res_out_ev.model_copy(update={"content": {"fabricated": True}})], res, sc)

    # Missing required output when capture_full_io=True is rejected
    res_with_ref = res.model_copy(update={"output_ref": "ref_1"})
    items_no_io = collect_evidence(res_with_ref, RedactionConfig(capture_full_io=False))
    validate_evidence_collection(items_no_io, res_with_ref, sc, redaction_config=RedactionConfig(capture_full_io=False))
    with pytest.raises(ValueError, match="output content does not match"):
        validate_evidence_collection(items_no_io, res_with_ref, sc, redaction_config=RedactionConfig(capture_full_io=True))
    with pytest.raises(ValueError, match="timestamp does not match"):
        validate_evidence_collection(
            [items[0].model_copy(update={"timestamp": datetime(2026, 12, 30, 11, 0, 0, tzinfo=timezone.utc)})],
            res,
            sc,
        )
    with pytest.raises(ValueError, match="timestamp does not match"):
        validate_evidence_collection(
            [res_out_ev.model_copy(update={"timestamp": datetime(2026, 12, 30, 11, 0, 0, tzinfo=timezone.utc)})],
            res,
            sc,
        )

    err_res = ExecutionResult(
        execution_id="exec_1",
        evaluation_id="eval_1",
        scenario_id="sc_1",
        status=ExecutionStatus.FAILED,
        error="Auth failed sk-1234567890abcdef1234",
        started_at=NOW,
        completed_at=NOW,
    )
    err_items = collect_evidence(err_res)
    validate_evidence_collection(err_items, err_res)
    with pytest.raises(ValueError, match="error content does not match"):
        validate_evidence_collection(
            [err_items[1].model_copy(update={"content": {"error": "fabricated"}})],
            err_res,
        )
