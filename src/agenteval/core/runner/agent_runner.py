from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from datetime import datetime, timezone
import threading
from typing import Any

from langgraph.pregel import Pregel

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.runner.context_manager import prepare_execution_request
from agenteval.core.runner.schemas import ExecutionResult, ExecutionStatus
from agenteval.core.runner.workflow_runner import (
    _EXECUTION_SEMAPHORE,
    _MAX_CONCURRENT_EXECUTIONS,
)
from agenteval.core.scenarios.schemas import EvaluationScope, Scenario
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
) -> ExecutionResult:
    """Execute a single targeted logical agent in isolation when supported."""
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

    acquired_bg_permit = False
    if timeout_seconds is not None:
        acquired_bg_permit = _EXECUTION_SEMAPHORE.acquire(blocking=False)
        if not acquired_bg_permit:
            return ExecutionResult(
                execution_id=request.execution_id,
                evaluation_id=request.evaluation_id,
                scenario_id=request.scenario_id,
                repetition_number=request.repetition_number,
                agent_id=target_agent_id,
                status=ExecutionStatus.FAILED,
                error="Execution capacity exhausted due to active or timed-out background workflows.",
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                metadata={
                    "allow_side_effects": allow_side_effects,
                    "failure_reason": "execution_capacity_exhausted",
                    "background_execution_limit": _MAX_CONCURRENT_EXECUTIONS,
                },
            )

    permit_released = False
    permit_lock = threading.Lock()
    submitted = False

    def _release_once() -> None:
        nonlocal permit_released
        with permit_lock:
            if not permit_released:
                permit_released = True
                _EXECUTION_SEMAPHORE.release()

    try:
        compiled = workflow if workflow is not None else load_workflow(config)
        discovered_nodes = discover_nodes(compiled)
        mappings = map_agents_to_nodes(config, discovered_nodes)
        node_names = mappings.get(target_agent_id or "", [])

        if len(node_names) != 1 or not hasattr(compiled.nodes.get(node_names[0]), "invoke"):
            return ExecutionResult(
                execution_id=request.execution_id,
                evaluation_id=request.evaluation_id,
                scenario_id=request.scenario_id,
                repetition_number=request.repetition_number,
                agent_id=target_agent_id,
                status=ExecutionStatus.FAILED,
                error=(
                    f"Isolated execution is not supported for agent '{target_agent_id}' "
                    f"(mapped nodes: {node_names})."
                ),
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                metadata={
                    "allow_side_effects": allow_side_effects,
                    "failure_reason": "unsupported_isolated_execution",
                },
            )

        node = compiled.nodes[node_names[0]]
        filtered_input = {k: v for k, v in deepcopy(request.input).items() if v is not None}
        state: dict[str, Any] = {
            **deepcopy(request.context.initial_state),
            **filtered_input,
        }
        invoke_config: dict[str, Any] = {
            "configurable": {
                "thread_id": request.context.session_id,
                "allow_side_effects": allow_side_effects,
            }
        }

        if timeout_seconds is not None:
            def _invoke_with_release() -> Any:
                try:
                    return node.invoke(state, config=invoke_config)
                finally:
                    _release_once()

            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(_invoke_with_release)
            submitted = True
            future.add_done_callback(lambda _: _release_once())
            done, _ = wait([future], timeout=timeout_seconds)
            if future not in done:
                executor.shutdown(wait=False, cancel_futures=True)
                if future.cancelled():
                    _release_once()
                return ExecutionResult(
                    execution_id=request.execution_id,
                    evaluation_id=request.evaluation_id,
                    scenario_id=request.scenario_id,
                    repetition_number=request.repetition_number,
                    agent_id=target_agent_id,
                    status=ExecutionStatus.TIMED_OUT,
                    error=(
                        f"Agent execution exceeded soft timeout of {timeout_seconds}s "
                        "(underlying execution may still be running)."
                    ),
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc),
                    metadata={
                        "allow_side_effects": allow_side_effects,
                        "background_may_still_be_running": True,
                    },
                )
            executor.shutdown(wait=False)
            raw_output = future.result()
        else:
            raw_output = node.invoke(state, config=invoke_config)

        output = raw_output if isinstance(raw_output, dict) else {"result": raw_output}
        return ExecutionResult(
            execution_id=request.execution_id,
            evaluation_id=request.evaluation_id,
            scenario_id=request.scenario_id,
            repetition_number=request.repetition_number,
            agent_id=target_agent_id,
            status=ExecutionStatus.COMPLETED,
            output=output,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={"allow_side_effects": allow_side_effects},
        )
    except Exception as exc:
        return ExecutionResult(
            execution_id=request.execution_id,
            evaluation_id=request.evaluation_id,
            scenario_id=request.scenario_id,
            repetition_number=request.repetition_number,
            agent_id=target_agent_id,
            status=ExecutionStatus.FAILED,
            error=f"{type(exc).__name__}: {exc}",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={"allow_side_effects": allow_side_effects},
        )
    finally:
        if acquired_bg_permit and not submitted:
            _release_once()
