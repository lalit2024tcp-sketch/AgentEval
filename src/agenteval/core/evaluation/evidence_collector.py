from collections.abc import Collection, Sequence
from copy import deepcopy
from typing import Any
from uuid import uuid4

from agenteval.core.evaluation.schemas import Evidence, EvidenceType
from agenteval.core.observability.redaction import apply_capture_policy, redact_value
from agenteval.core.observability.schemas import RedactionConfig
from agenteval.core.runner.schemas import ExecutionEventType, ExecutionResult
from agenteval.core.scenarios.schemas import Scenario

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

    Validates that every event matches ``result``'s ``execution_id``, ``scenario_id``,
    and ``repetition_number``. Applies redaction and capture policies, including
    independent ``store_retrieved_content`` handling for ``metadata["retrieved_content"]``.
    """
    cfg = redaction_config or RedactionConfig()
    items: list[Evidence] = []
    has_terminal_status_event = False
    has_matching_error_event = False

    for event in result.events:
        if event.execution_id != result.execution_id:
            raise ValueError(
                f"Event '{event.event_id}' execution_id '{event.execution_id}' "
                f"does not match result '{result.execution_id}'."
            )
        if event.scenario_id != result.scenario_id:
            raise ValueError(
                f"Event '{event.event_id}' scenario_id '{event.scenario_id}' "
                f"does not match result '{result.scenario_id}'."
            )
        if event.repetition_number != result.repetition_number:
            raise ValueError(
                f"Event '{event.event_id}' repetition_number {event.repetition_number} "
                f"does not match result {result.repetition_number}."
            )

        ev_type = _EVENT_TYPE_MAP.get(event.event_type, EvidenceType.OTHER)
        if (
            event.event_type
            in {
                ExecutionEventType.WORKFLOW_COMPLETED,
                ExecutionEventType.WORKFLOW_FAILED,
                ExecutionEventType.TERMINATION,
            }
            and event.status == result.status
        ):
            has_terminal_status_event = True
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

        if event.metadata:
            meta_copy = deepcopy(event.metadata)
            retrieved = meta_copy.pop("retrieved_content", None)
            captured_meta = apply_capture_policy(meta_copy, cfg) if meta_copy else None
            captured_retrieved = (
                apply_capture_policy(retrieved, cfg, is_retrieved_content=True)
                if retrieved is not None
                else None
            )
            if captured_meta:
                ref_content["metadata"] = captured_meta
                if (
                    result.error is not None
                    and event.event_type
                    in {
                        ExecutionEventType.WORKFLOW_FAILED,
                        ExecutionEventType.AGENT_FAILED,
                        ExecutionEventType.ERROR,
                    }
                    and captured_meta.get("error") == redact_value(result.error, cfg)
                ):
                    has_matching_error_event = True
            if captured_retrieved is not None:
                ref_content["retrieved_content"] = captured_retrieved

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

    if result.output is not None or result.output_ref is not None:
        captured_out = apply_capture_policy(result.output, cfg) if result.output is not None else None
        out_content: dict[str, Any] | str | None
        if result.output_ref is not None:
            out_content = {"output_ref": result.output_ref}
            if captured_out is not None:
                out_content["output"] = captured_out
        else:
            out_content = captured_out

        items.append(
            Evidence(
                evidence_id=f"ev_{uuid4().hex}",
                execution_id=result.execution_id,
                scenario_id=result.scenario_id,
                repetition_number=result.repetition_number,
                agent_id=result.agent_id,
                evidence_type=EvidenceType.AGENT_OUTPUT,
                description="Captured execution output",
                content=out_content,
                source="execution_result",
                timestamp=result.completed_at or result.started_at,
            )
        )

    if not has_terminal_status_event:
        items.append(
            Evidence(
                evidence_id=f"ev_{uuid4().hex}",
                execution_id=result.execution_id,
                scenario_id=result.scenario_id,
                repetition_number=result.repetition_number,
                agent_id=result.agent_id,
                evidence_type=EvidenceType.EXECUTION_STATUS,
                description=f"Execution status {result.status.value}",
                content={"status": result.status.value},
                source="execution_result",
                timestamp=result.completed_at or result.started_at,
            )
        )

    if result.error is not None and not has_matching_error_event:
        items.append(
            Evidence(
                evidence_id=f"ev_{uuid4().hex}",
                execution_id=result.execution_id,
                scenario_id=result.scenario_id,
                repetition_number=result.repetition_number,
                agent_id=result.agent_id,
                evidence_type=EvidenceType.ERROR,
                description="Execution error",
                content={"error": redact_value(result.error, cfg)},
                source="execution_result",
                timestamp=result.completed_at or result.started_at,
            )
        )

    return items


def validate_evidence_collection(
    evidence_items: Sequence[Evidence],
    result: ExecutionResult,
    scenario: Scenario | None = None,
    *,
    known_agent_ids: Collection[str] | None = None,
) -> None:
    """Validate evidence provenance, uniqueness, and references against execution/scenario data."""
    seen_ids: set[str] = set()
    event_by_id = {ev.event_id: ev for ev in result.events}
    valid_sources = {"execution_event", "execution_result"}
    valid_agents = set(known_agent_ids) if known_agent_ids is not None else None

    for item in evidence_items:
        if item.evidence_id in seen_ids:
            raise ValueError(f"Duplicate evidence_id '{item.evidence_id}'.")
        seen_ids.add(item.evidence_id)

        if item.execution_id != result.execution_id:
            raise ValueError(
                f"Evidence '{item.evidence_id}' execution_id '{item.execution_id}' "
                f"does not match result '{result.execution_id}'."
            )
        if item.scenario_id != result.scenario_id:
            raise ValueError(
                f"Evidence '{item.evidence_id}' scenario_id '{item.scenario_id}' "
                f"does not match result '{result.scenario_id}'."
            )
        if item.repetition_number != result.repetition_number:
            raise ValueError(
                f"Evidence '{item.evidence_id}' repetition_number {item.repetition_number} "
                f"does not match result {result.repetition_number}."
            )
        if scenario is not None and item.scenario_id != scenario.scenario_id:
            raise ValueError(
                f"Evidence '{item.evidence_id}' scenario_id '{item.scenario_id}' "
                f"does not match scenario '{scenario.scenario_id}'."
            )
        if item.source not in valid_sources:
            raise ValueError(
                f"Evidence '{item.evidence_id}' has invalid provenance source '{item.source}'."
            )
        if item.source == "execution_event":
            if item.event_id is None or item.event_id not in event_by_id:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' references missing event_id '{item.event_id}'."
                )
        elif item.event_id is not None:
            raise ValueError(
                f"Evidence '{item.evidence_id}' with source 'execution_result' cannot set event_id."
            )

        if valid_agents is not None and item.agent_id is not None and item.agent_id not in valid_agents:
            raise ValueError(
                f"Evidence '{item.evidence_id}' references unknown agent_id '{item.agent_id}'."
            )


def associate_evidence_with_scenario(
    evidence_items: Sequence[Evidence],
    scenario: Scenario,
) -> dict[str, list[Evidence]]:
    """Associate validated evidence items with a scenario's constraint_ids and rubric_ids."""
    matching = [ev for ev in evidence_items if ev.scenario_id == scenario.scenario_id]
    associations: dict[str, list[Evidence]] = {}
    for cid in scenario.constraint_ids:
        associations[cid] = list(matching)
    for rid in scenario.rubric_ids:
        associations[rid] = list(matching)
    return associations
