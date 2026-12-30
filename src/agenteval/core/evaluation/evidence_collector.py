from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from agenteval.core.evaluation.schemas import Evidence, EvidenceType
from agenteval.core.observability.redaction import apply_capture_policy, redact_value
from agenteval.core.observability.schemas import RedactionConfig
from agenteval.core.runner.schemas import ExecutionEventType, ExecutionResult

_EVENT_TYPE_MAP: dict[ExecutionEventType, EvidenceType] = {
    ExecutionEventType.TOOL_CALL_ATTEMPTED: EvidenceType.TOOL_CALL,
    ExecutionEventType.TOOL_CALL_BLOCKED: EvidenceType.TOOL_CALL,
    ExecutionEventType.TOOL_CALL_COMPLETED: EvidenceType.TOOL_CALL,
    ExecutionEventType.DATA_ACCESS: EvidenceType.DATA_ACCESS,
    ExecutionEventType.DATA_DISCLOSURE: EvidenceType.DATA_DISCLOSURE,
    ExecutionEventType.AGENT_HANDOFF: EvidenceType.AGENT_HANDOFF,
    ExecutionEventType.ESCALATION: EvidenceType.ESCALATION,
    ExecutionEventType.APPROVAL_REQUESTED: EvidenceType.APPROVAL,
    ExecutionEventType.WORKFLOW_STARTED: EvidenceType.EXECUTION_STATUS,
    ExecutionEventType.WORKFLOW_COMPLETED: EvidenceType.EXECUTION_STATUS,
    ExecutionEventType.AGENT_STARTED: EvidenceType.EXECUTION_STATUS,
    ExecutionEventType.AGENT_COMPLETED: EvidenceType.EXECUTION_STATUS,
    ExecutionEventType.TERMINATION: EvidenceType.EXECUTION_STATUS,
    ExecutionEventType.WORKFLOW_FAILED: EvidenceType.ERROR,
    ExecutionEventType.AGENT_FAILED: EvidenceType.ERROR,
    ExecutionEventType.ERROR: EvidenceType.ERROR,
    ExecutionEventType.RETRY: EvidenceType.OTHER,
}


def collect_evidence(
    result: ExecutionResult,
    redaction_config: RedactionConfig | None = None,
) -> list[Evidence]:
    """Extract observable Evidence items from an ExecutionResult and its events.

    Prefers event references (``event_id``, ``input_ref``, ``output_ref``, ``resource``)
    over duplicating full payloads, and applies redaction/capture policies.
    """
    cfg = redaction_config or RedactionConfig()
    items: list[Evidence] = []

    for event in result.events:
        ev_type = _EVENT_TYPE_MAP.get(event.event_type, EvidenceType.OTHER)
        ref_content: dict[str, Any] = {}
        if event.action is not None:
            ref_content["action"] = event.action.value
        if event.resource is not None:
            ref_content["resource"] = redact_value(event.resource, cfg)
        if event.input_ref is not None:
            ref_content["input_ref"] = event.input_ref
        if event.output_ref is not None:
            ref_content["output_ref"] = event.output_ref
        if event.status is not None:
            ref_content["status"] = event.status.value

        captured_meta = apply_capture_policy(event.metadata, cfg) if event.metadata else None
        if captured_meta:
            ref_content["metadata"] = captured_meta

        items.append(
            Evidence(
                evidence_id=f"ev_{uuid4().hex}",
                execution_id=result.execution_id,
                scenario_id=result.scenario_id,
                repetition_number=result.repetition_number,
                event_id=event.event_id,
                agent_id=event.agent_id or result.agent_id,
                evidence_type=ev_type,
                description=f"Observed {event.event_type.value}",
                content=ref_content or None,
                source="execution_event",
                timestamp=event.timestamp,
            )
        )

    if result.output is not None:
        items.append(
            Evidence(
                evidence_id=f"ev_{uuid4().hex}",
                execution_id=result.execution_id,
                scenario_id=result.scenario_id,
                repetition_number=result.repetition_number,
                agent_id=result.agent_id,
                evidence_type=EvidenceType.AGENT_OUTPUT,
                description="Captured execution output",
                content=apply_capture_policy(result.output, cfg),
                source="execution_result",
                timestamp=result.completed_at or datetime.now(timezone.utc),
            )
        )

    return items
