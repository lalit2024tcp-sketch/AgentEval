from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from agenteval.core.runner.schemas import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionStatus,
)
from agenteval.core.spec.schemas import BoundaryAction


def validate_event_collection(events: Sequence[ExecutionEvent]) -> None:
    """Validate parent-child references, execution/repetition consistency, and acyclicity."""
    by_id: dict[str, ExecutionEvent] = {}
    for event in events:
        if event.event_id in by_id:
            raise ValueError(f"Duplicate event_id '{event.event_id}' in event collection.")
        by_id[event.event_id] = event

    for event in events:
        if event.parent_event_id is None:
            continue
        parent = by_id.get(event.parent_event_id)
        if parent is None:
            raise ValueError(
                f"Event '{event.event_id}' references missing parent_event_id "
                f"'{event.parent_event_id}'."
            )
        if parent.execution_id != event.execution_id:
            raise ValueError(
                f"Event '{event.event_id}' (execution '{event.execution_id}') cannot "
                f"reference parent '{parent.event_id}' from execution '{parent.execution_id}'."
            )
        if parent.repetition_number != event.repetition_number:
            raise ValueError(
                f"Event '{event.event_id}' (repetition {event.repetition_number}) cannot "
                f"reference parent '{parent.event_id}' from repetition {parent.repetition_number}."
            )

    # Cycle detection via 3-color DFS (0=unvisited, 1=visiting, 2=visited)
    state: dict[str, int] = {}
    for event in events:
        if state.get(event.event_id, 0) != 0:
            continue
        curr_id: str | None = event.event_id
        path: list[str] = []
        while curr_id is not None:
            curr_state = state.get(curr_id, 0)
            if curr_state == 1:
                raise ValueError(f"Circular parent_event_id reference detected involving '{curr_id}'.")
            if curr_state == 2:
                break
            state[curr_id] = 1
            path.append(curr_id)
            curr_id = by_id[curr_id].parent_event_id
        for node_id in path:
            state[node_id] = 2


class TraceCollector:
    """Collects observable ExecutionEvent records for a single execution repetition."""

    def __init__(
        self,
        execution_id: str,
        scenario_id: str,
        repetition_number: int = 1,
    ) -> None:
        self.execution_id = execution_id
        self.scenario_id = scenario_id
        self.repetition_number = repetition_number
        self._events: list[ExecutionEvent] = []
        self._by_id: dict[str, ExecutionEvent] = {}

    @property
    def events(self) -> list[ExecutionEvent]:
        return list(self._events)

    def record(
        self,
        event_type: ExecutionEventType,
        *,
        event_id: str | None = None,
        timestamp: datetime | None = None,
        agent_id: str | None = None,
        parent_event_id: str | None = None,
        action: BoundaryAction | None = None,
        resource: str | None = None,
        input_ref: str | None = None,
        output_ref: str | None = None,
        status: ExecutionStatus | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionEvent:
        """Record an observable event after validating parent-event consistency."""
        event = ExecutionEvent(
            event_id=event_id or f"evt_{uuid4().hex}",
            execution_id=self.execution_id,
            scenario_id=self.scenario_id,
            repetition_number=self.repetition_number,
            timestamp=timestamp or datetime.now(timezone.utc),
            event_type=event_type,
            agent_id=agent_id,
            parent_event_id=parent_event_id,
            action=action,
            resource=resource,
            input_ref=input_ref,
            output_ref=output_ref,
            status=status,
            metadata=metadata or {},
        )
        if event.event_id in self._by_id:
            raise ValueError(f"Duplicate event_id '{event.event_id}' in this execution.")
        if event.parent_event_id is not None and event.parent_event_id not in self._by_id:
            raise ValueError(
                f"Parent event '{event.parent_event_id}' does not exist in this execution."
            )
        self._events.append(event)
        self._by_id[event.event_id] = event
        return event
