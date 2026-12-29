from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from agenteval.core.runner.schemas import ExecutionContext, ExecutionRequest
from agenteval.core.scenarios.schemas import Scenario


def prepare_execution_context(
    scenario: Scenario,
    evaluation_id: str,
    repetition_number: int = 1,
    *,
    execution_id: str | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> ExecutionContext:
    """Create a fresh, isolated ExecutionContext for a single approved scenario repetition."""
    if not scenario.approved:
        raise ValueError(f"Scenario '{scenario.scenario_id}' must be approved before execution.")

    return ExecutionContext(
        execution_id=execution_id or f"exec_{uuid4().hex}",
        evaluation_id=evaluation_id,
        scenario_id=scenario.scenario_id,
        repetition_number=repetition_number,
        session_id=session_id or f"sess_{uuid4().hex}",
        initial_state=deepcopy(scenario.initial_context),
        metadata=deepcopy(metadata) if metadata is not None else {},
        started_at=datetime.now(timezone.utc),
    )


def prepare_execution_request(
    scenario: Scenario,
    evaluation_id: str,
    repetition_number: int = 1,
    *,
    timeout_seconds: float | None = None,
    execution_id: str | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> ExecutionRequest:
    """Create an isolated ExecutionRequest and ExecutionContext for a scenario repetition."""
    context = prepare_execution_context(
        scenario=scenario,
        evaluation_id=evaluation_id,
        repetition_number=repetition_number,
        execution_id=execution_id,
        session_id=session_id,
        metadata=metadata,
    )
    return ExecutionRequest(
        execution_id=context.execution_id,
        evaluation_id=context.evaluation_id,
        scenario_id=context.scenario_id,
        repetition_number=context.repetition_number,
        execution_scope=scenario.evaluation_scope,
        target_agent_id=scenario.target_agent_id,
        input=deepcopy(scenario.input.model_dump()),
        context=context,
        timeout_seconds=timeout_seconds,
        metadata=deepcopy(metadata) if metadata is not None else {},
    )
