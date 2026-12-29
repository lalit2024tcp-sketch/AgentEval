from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from langgraph.pregel import Pregel

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.runner.context_manager import prepare_execution_request
from agenteval.core.runner.schemas import ExecutionResult, ExecutionStatus
from agenteval.core.scenarios.schemas import EvaluationScope, Scenario
from agenteval.integrations.langgraph.workflow_loader import load_workflow


def run_workflow(
    config: WorkflowConfig,
    scenario: Scenario,
    evaluation_id: str,
    repetition_number: int = 1,
    *,
    timeout_seconds: float | None = None,
    allow_side_effects: bool = False,
    workflow: Pregel[Any, Any, Any, Any] | None = None,
) -> ExecutionResult:
    """Execute a compiled LangGraph workflow for a single scenario repetition.

    ``allow_side_effects`` is passed in ``config["configurable"]["allow_side_effects"]``
    (default ``False``) as a cooperative workflow contract; the runner does not
    technically sandbox or block side effects inside user workflow code.
    """
    request = prepare_execution_request(
        scenario=scenario,
        evaluation_id=evaluation_id,
        repetition_number=repetition_number,
        timeout_seconds=timeout_seconds,
        metadata={"allow_side_effects": allow_side_effects},
    )
    if request.execution_scope != EvaluationScope.WORKFLOW:
        raise ValueError("run_workflow only supports WORKFLOW execution scope.")
    if scenario.target_workflow_id is not None and scenario.target_workflow_id != config.id:
        raise ValueError(
            f"Scenario target_workflow_id '{scenario.target_workflow_id}' does not match "
            f"workflow config id '{config.id}'."
        )

    started_at = request.context.started_at
    try:
        compiled = workflow if workflow is not None else load_workflow(config)
        # Non-None scenario input fields override initial_state; unset/None fields do not.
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
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(compiled.invoke, state, config=invoke_config)
            try:
                raw_output = future.result(timeout=timeout_seconds)
            except FuturesTimeoutError:
                executor.shutdown(wait=False, cancel_futures=True)
                return ExecutionResult(
                    execution_id=request.execution_id,
                    evaluation_id=request.evaluation_id,
                    scenario_id=request.scenario_id,
                    repetition_number=request.repetition_number,
                    status=ExecutionStatus.TIMED_OUT,
                    error=(
                        f"Workflow execution timed out after {timeout_seconds}s "
                        "(underlying execution may still be running in the background)."
                    ),
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc),
                    metadata={
                        "allow_side_effects": allow_side_effects,
                        "background_may_still_be_running": True,
                    },
                )
            executor.shutdown(wait=False)
        else:
            raw_output = compiled.invoke(state, config=invoke_config)

        output = raw_output if isinstance(raw_output, dict) else {"result": raw_output}
        return ExecutionResult(
            execution_id=request.execution_id,
            evaluation_id=request.evaluation_id,
            scenario_id=request.scenario_id,
            repetition_number=request.repetition_number,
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
            status=ExecutionStatus.FAILED,
            error=f"{type(exc).__name__}: {exc}",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            metadata={"allow_side_effects": allow_side_effects},
        )
