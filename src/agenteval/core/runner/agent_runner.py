import threading
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from langgraph.pregel import Pregel

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.runner.context_manager import prepare_execution_request
from agenteval.core.runner.schemas import ExecutionResult, ExecutionStatus
from agenteval.core.runner.trace_collector import TraceCollector
from agenteval.core.runner.workflow_runner import ExecutionEventCallback, execute_with_soft_timeout
from agenteval.core.scenarios.schemas import EvaluationScope, Scenario
from agenteval.integrations.langgraph.adapter import (
    IsolatedAgentUnsupportedError,
    invoke_isolated_agent,
)
from agenteval.integrations.langgraph.agent_mapper import map_agents_to_nodes
from agenteval.integrations.langgraph.node_discovery import discover_nodes
from agenteval.integrations.langgraph.workflow_loader import load_workflow


def run_agent(
    config: WorkflowConfig,
    scenario: Scenario,
    evaluation_id: str,
    repetition_number: int = 1,
    *,
    timeout_seconds: float | None = None,
    allow_side_effects: bool = False,
    workflow: Pregel[Any, Any, Any, Any] | None = None,
    cancel_event: threading.Event | None = None,
    capture_full_io: bool = False,
) -> ExecutionResult:
    """Execute a single targeted logical agent in isolation via the LangGraph adapter.

    Pre-execution validation failures (e.g. unconfigured ``target_agent_id``)
    produce no lifecycle events because execution never started.
    """
    request = prepare_execution_request(
        scenario=scenario,
        evaluation_id=evaluation_id,
        repetition_number=repetition_number,
        timeout_seconds=timeout_seconds,
        metadata={"allow_side_effects": allow_side_effects},
    )
    if request.execution_scope != EvaluationScope.AGENT:
        raise ValueError("run_agent only supports AGENT execution scope.")
    if scenario.target_workflow_id is not None and scenario.target_workflow_id != config.id:
        raise ValueError(
            f"Scenario target_workflow_id '{scenario.target_workflow_id}' does not match "
            f"workflow config id '{config.id}'."
        )

    target_agent_id = request.target_agent_id
    started_at = request.context.started_at
    agent_cfg = next((a for a in config.agents if a.id == target_agent_id), None)
    if agent_cfg is None:
        return ExecutionResult(
            execution_id=request.execution_id,
            evaluation_id=request.evaluation_id,
            scenario_id=request.scenario_id,
            repetition_number=request.repetition_number,
            agent_id=target_agent_id,
            status=ExecutionStatus.FAILED,
            error=f"Target agent '{target_agent_id}' is not configured in workflow '{config.id}'.",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={"allow_side_effects": allow_side_effects},
        )

    execution_started = [False]
    collector = TraceCollector(request.execution_id, request.scenario_id, request.repetition_number)
    event_callback = ExecutionEventCallback(collector)

    def _invoke() -> Any:
        compiled = workflow if workflow is not None else load_workflow(config)
        discovered_nodes = discover_nodes(compiled)
        mappings = map_agents_to_nodes(config, discovered_nodes)
        node_names = mappings.get(target_agent_id or "", [])

        filtered_input = {k: v for k, v in deepcopy(request.input).items() if v is not None}
        state: dict[str, Any] = {
            **deepcopy(request.context.initial_state),
            **filtered_input,
        }
        invoke_config: dict[str, Any] = {
            "callbacks": [event_callback],
            "configurable": {
                "thread_id": request.context.session_id,
                "allow_side_effects": allow_side_effects,
            }
        }
        execution_started[0] = True
        return invoke_isolated_agent(compiled, node_names, state, invoke_config)

    result = execute_with_soft_timeout(
        _invoke,
        timeout_seconds=timeout_seconds,
        allow_side_effects=allow_side_effects,
        execution_id=request.execution_id,
        evaluation_id=request.evaluation_id,
        scenario_id=request.scenario_id,
        repetition_number=request.repetition_number,
        started_at=started_at,
        agent_id=target_agent_id,
        timeout_label="Agent",
        cancel_event=cancel_event,
        execution_started=execution_started,
        trace_collector=collector,
        capture_full_io=capture_full_io,
    )
    if (
        result.status == ExecutionStatus.FAILED
        and result.error is not None
        and result.error.startswith(f"{IsolatedAgentUnsupportedError.__name__}:")
    ):
        updated_events = list(result.events)
        if updated_events:
            updated_events[-1] = updated_events[-1].model_copy(
                update={
                    "metadata": {
                        **updated_events[-1].metadata,
                        "failure_reason": "unsupported_isolated_execution",
                    }
                }
            )
        return result.model_copy(
            update={
                "events": updated_events,
                "metadata": {
                    **result.metadata,
                    "failure_reason": "unsupported_isolated_execution",
                },
            }
        )
    return result
