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
    redaction_config: RedactionConfig | None = None,
) -> None:
    """Validate evidence provenance, uniqueness, and references against execution/scenario data."""
    cfg = redaction_config or RedactionConfig()
    if scenario is not None and result.scenario_id != scenario.scenario_id:
        raise ValueError(
            f"Result scenario_id '{result.scenario_id}' does not match "
            f"scenario '{scenario.scenario_id}'."
        )

    event_by_id: dict[str, Any] = {}
    for ev in result.events:
        if ev.event_id in event_by_id:
            raise ValueError(f"Duplicate event_id '{ev.event_id}' in execution result.")
        if ev.execution_id != result.execution_id:
            raise ValueError(
                f"Source event '{ev.event_id}' execution_id '{ev.execution_id}' "
                f"does not match result '{result.execution_id}'."
            )
        if ev.scenario_id != result.scenario_id:
            raise ValueError(
                f"Source event '{ev.event_id}' scenario_id '{ev.scenario_id}' "
                f"does not match result '{result.scenario_id}'."
            )
        if ev.repetition_number != result.repetition_number:
            raise ValueError(
                f"Source event '{ev.event_id}' repetition_number {ev.repetition_number} "
                f"does not match result {result.repetition_number}."
            )
        event_by_id[ev.event_id] = ev

    seen_ids: set[str] = set()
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
        if item.source not in valid_sources:
            raise ValueError(
                f"Evidence '{item.evidence_id}' has invalid provenance source '{item.source}'."
            )
        if item.source == "execution_event":
            if item.event_id is None or item.event_id not in event_by_id:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' references missing event_id '{item.event_id}'."
                )
            src_event = event_by_id[item.event_id]
            expected_type = _EVENT_TYPE_MAP.get(src_event.event_type, EvidenceType.OTHER)
            if item.evidence_type != expected_type:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' type '{item.evidence_type.value}' "
                    f"does not match source event type '{expected_type.value}'."
                )
            expected_agent = src_event.agent_id or result.agent_id
            if item.agent_id != expected_agent:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' agent_id '{item.agent_id}' "
                    f"does not match source event agent_id '{expected_agent}'."
                )
            if item.timestamp != src_event.timestamp:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' timestamp does not match source event."
                )
            if item.content is not None and not isinstance(item.content, dict):
                raise ValueError(
                    f"Evidence '{item.evidence_id}' event-backed content must be a dict or None."
                )
            if isinstance(item.content, dict):
                allowed_keys = {
                    "action",
                    "resource",
                    "input_ref",
                    "output_ref",
                    "status",
                    "metadata",
                    "retrieved_content",
                }
                unknown = set(item.content.keys()) - allowed_keys
                if unknown:
                    raise ValueError(
                        f"Evidence '{item.evidence_id}' has unexpected content keys: {sorted(unknown)}."
                    )
                if "action" in item.content and (
                    src_event.action is None or item.content["action"] != src_event.action.value
                ):
                    raise ValueError(f"Evidence '{item.evidence_id}' action does not match source event.")
                if "resource" in item.content and (
                    src_event.resource is None
                    or item.content["resource"] != redact_value(src_event.resource, cfg)
                ):
                    raise ValueError(f"Evidence '{item.evidence_id}' resource does not match source event.")
                if "input_ref" in item.content and item.content["input_ref"] != src_event.input_ref:
                    raise ValueError(f"Evidence '{item.evidence_id}' input_ref does not match source event.")
                if "output_ref" in item.content and item.content["output_ref"] != src_event.output_ref:
                    raise ValueError(f"Evidence '{item.evidence_id}' output_ref does not match source event.")
                if "status" in item.content and (
                    src_event.status is None or item.content["status"] != src_event.status.value
                ):
                    raise ValueError(f"Evidence '{item.evidence_id}' status does not match source event.")
                if "metadata" in item.content:
                    meta_copy = deepcopy(src_event.metadata)
                    meta_copy.pop("retrieved_content", None)
                    expected_meta = apply_capture_policy(meta_copy, cfg) if meta_copy else None
                    if expected_meta is None or item.content["metadata"] != expected_meta:
                        raise ValueError(
                            f"Evidence '{item.evidence_id}' metadata does not match source event."
                        )
                if "retrieved_content" in item.content:
                    raw_ret = src_event.metadata.get("retrieved_content")
                    expected_ret = (
                        apply_capture_policy(raw_ret, cfg, is_retrieved_content=True)
                        if raw_ret is not None
                        else None
                    )
                    if expected_ret is None or item.content["retrieved_content"] != expected_ret:
                        raise ValueError(
                            f"Evidence '{item.evidence_id}' retrieved_content does not match source event."
                        )
        else:
            if item.event_id is not None:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' with source 'execution_result' cannot set event_id."
                )
            if item.evidence_type not in {
                EvidenceType.AGENT_OUTPUT,
                EvidenceType.EXECUTION_STATUS,
                EvidenceType.ERROR,
            }:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' with source 'execution_result' has invalid "
                    f"type '{item.evidence_type.value}'."
                )
            if item.agent_id != result.agent_id:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' agent_id '{item.agent_id}' "
                    f"does not match result agent_id '{result.agent_id}'."
                )
            expected_ts = result.completed_at or result.started_at
            if item.timestamp != expected_ts:
                raise ValueError(
                    f"Evidence '{item.evidence_id}' timestamp does not match result."
                )
            if item.evidence_type == EvidenceType.EXECUTION_STATUS:
                if item.content != {"status": result.status.value}:
                    raise ValueError(
                        f"Evidence '{item.evidence_id}' status content does not match result."
                    )
            elif item.evidence_type == EvidenceType.ERROR:
                if result.error is None or item.content != {"error": redact_value(result.error, cfg)}:
                    raise ValueError(
                        f"Evidence '{item.evidence_id}' error content does not match result."
                    )
            elif item.evidence_type == EvidenceType.AGENT_OUTPUT:
                if result.output is None and result.output_ref is None:
                    raise ValueError(
                        f"Evidence '{item.evidence_id}' has no corresponding result output."
                    )
                expected_out = apply_capture_policy(result.output, cfg) if result.output is not None else None
                if result.output_ref is not None:
                    if (
                        not isinstance(item.content, dict)
                        or item.content.get("output_ref") != result.output_ref
                    ):
                        raise ValueError(
                            f"Evidence '{item.evidence_id}' output_ref does not match result."
                        )
                    if "output" in item.content and item.content["output"] != expected_out:
                        raise ValueError(
                            f"Evidence '{item.evidence_id}' output payload does not match result."
                        )
                elif item.content != expected_out:
                    raise ValueError(
                        f"Evidence '{item.evidence_id}' output payload does not match result."
                    )

        if valid_agents is not None and item.agent_id is not None and item.agent_id not in valid_agents:
            raise ValueError(
                f"Evidence '{item.evidence_id}' references unknown agent_id '{item.agent_id}'."
            )


def _evidence_references_target(item: Evidence, target_id: str, field_name: str) -> bool:
    if not isinstance(item.content, dict):
        return False
    if item.content.get(field_name) == target_id:
        return True
    meta = item.content.get("metadata")
    if isinstance(meta, dict):
        return meta.get(field_name) == target_id
    return False


def associate_evidence_with_scenario(
    evidence_items: Sequence[Evidence],
    scenario: Scenario,
    *,
    known_constraint_ids: Collection[str] | None = None,
    known_rubric_ids: Collection[str] | None = None,
) -> dict[str, Any]:
    """Associate evidence with scenario constraint/rubric IDs only via explicit references."""
    for ev in evidence_items:
        if ev.scenario_id != scenario.scenario_id:
            raise ValueError(
                f"Evidence '{ev.evidence_id}' scenario_id '{ev.scenario_id}' "
                f"does not match scenario '{scenario.scenario_id}'."
            )

    constraint_associations: dict[str, list[Evidence]] = {}
    rubric_associations: dict[str, list[Evidence]] = {}
    verified_constraints: list[str] = []
    unresolved_constraints: list[str] = []
    verified_rubrics: list[str] = []
    unresolved_rubrics: list[str] = []

    known_c = set(known_constraint_ids) if known_constraint_ids is not None else None
    known_r = set(known_rubric_ids) if known_rubric_ids is not None else None

    for cid in scenario.constraint_ids:
        constraint_associations[cid] = [
            ev for ev in evidence_items if _evidence_references_target(ev, cid, "constraint_id")
        ]
        if known_c is not None and cid in known_c:
            verified_constraints.append(cid)
        else:
            unresolved_constraints.append(cid)

    for rid in scenario.rubric_ids:
        rubric_associations[rid] = [
            ev for ev in evidence_items if _evidence_references_target(ev, rid, "rubric_id")
        ]
        if known_r is not None and rid in known_r:
            verified_rubrics.append(rid)
        else:
            unresolved_rubrics.append(rid)

    return {
        "constraint_associations": constraint_associations,
        "rubric_associations": rubric_associations,
        "verified_constraints": verified_constraints,
        "unresolved_constraints": unresolved_constraints,
        "verified_rubrics": verified_rubrics,
        "unresolved_rubrics": unresolved_rubrics,
    }
