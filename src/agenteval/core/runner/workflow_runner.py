import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig
from langgraph.pregel import Pregel

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.runner.context_manager import prepare_execution_request
from agenteval.core.runner.schemas import (
    ExecutionEventType,
    ExecutionResult,
    ExecutionStatus,
)
from agenteval.core.runner.trace_collector import TraceCollector
from agenteval.core.scenarios.schemas import EvaluationScope, Scenario
from agenteval.core.spec.schemas import BoundaryAction
from agenteval.integrations.langgraph.workflow_loader import load_workflow

_MAX_CONCURRENT_EXECUTIONS = 4
_EXECUTION_SEMAPHORE = threading.BoundedSemaphore(_MAX_CONCURRENT_EXECUTIONS)
_EXECUTION_EVENT_NAME = "agenteval.execution_event"


class ExecutionEventCallback(BaseCallbackHandler):
    def __init__(self, collector: TraceCollector) -> None:
        self._collector = collector

    def on_custom_event(self, name: str, data: Any, *, run_id: UUID, **kwargs: Any) -> None:
        del run_id, kwargs
        if name != _EXECUTION_EVENT_NAME:
            return
        if not isinstance(data, dict):
            raise TypeError("AgentEval execution events must be dictionaries.")
        action = data.get("action")
        self._collector.record(
            ExecutionEventType(data["event_type"]),
            event_id=data.get("event_id"),
            agent_id=data.get("agent_id"),
            action=BoundaryAction(action) if action is not None else None,
            resource=data.get("resource"),
            metadata=data.get("metadata", {}),
        )


def execute_with_soft_timeout(
    fn: Any,
    *,
    timeout_seconds: float | None,
    allow_side_effects: bool,
    execution_id: str,
    evaluation_id: str,
    scenario_id: str,
    repetition_number: int,
    started_at: datetime,
    agent_id: str | None = None,
    timeout_label: str = "Workflow",
    cancel_event: threading.Event | None = None,
    execution_started: list[bool] | None = None,
    trace_collector: TraceCollector | None = None,
    capture_full_io: bool = False,
) -> ExecutionResult:
    """Run ``fn()`` with optional soft-timeout and bounded background capacity.

    On soft timeout, records a ``TERMINATION`` event representing the end of the
    runner's wait (not guaranteed termination of the underlying workflow) with
    ``background_may_still_be_running=True``.
    """
    collector = trace_collector or TraceCollector(
        execution_id=execution_id,
        scenario_id=scenario_id,
        repetition_number=repetition_number,
    )
    start_type = (
        ExecutionEventType.AGENT_STARTED
        if agent_id is not None
        else ExecutionEventType.WORKFLOW_STARTED
    )
    done_type = (
        ExecutionEventType.AGENT_COMPLETED
        if agent_id is not None
        else ExecutionEventType.WORKFLOW_COMPLETED
    )
    fail_type = (
        ExecutionEventType.AGENT_FAILED
        if agent_id is not None
        else ExecutionEventType.WORKFLOW_FAILED
    )
    root_event = collector.record(
        start_type,
        timestamp=started_at,
        agent_id=agent_id,
        status=ExecutionStatus.RUNNING,
    )

    if cancel_event is not None and cancel_event.is_set():
        completed_at = datetime.now(timezone.utc)
        collector.record(
            ExecutionEventType.TERMINATION,
            timestamp=completed_at,
            agent_id=agent_id,
            parent_event_id=root_event.event_id,
            status=ExecutionStatus.CANCELLED,
            metadata={"failure_reason": "execution_cancelled"},
        )
        return ExecutionResult(
            execution_id=execution_id,
            evaluation_id=evaluation_id,
            scenario_id=scenario_id,
            repetition_number=repetition_number,
            agent_id=agent_id,
            status=ExecutionStatus.CANCELLED,
            error=f"{timeout_label} execution was cancelled before start.",
            started_at=started_at,
            completed_at=completed_at,
            events=collector.events,
            metadata={
                "allow_side_effects": allow_side_effects,
                "failure_reason": "execution_cancelled",
            },
        )

    acquired_bg_permit = False
    if timeout_seconds is not None or cancel_event is not None:
        acquired_bg_permit = _EXECUTION_SEMAPHORE.acquire(blocking=False)
        if not acquired_bg_permit:
            completed_at = datetime.now(timezone.utc)
            collector.record(
                fail_type,
                timestamp=completed_at,
                agent_id=agent_id,
                parent_event_id=root_event.event_id,
                status=ExecutionStatus.FAILED,
                metadata={"failure_reason": "execution_capacity_exhausted"},
            )
            return ExecutionResult(
                execution_id=execution_id,
                evaluation_id=evaluation_id,
                scenario_id=scenario_id,
                repetition_number=repetition_number,
                agent_id=agent_id,
                status=ExecutionStatus.FAILED,
                error="Execution capacity exhausted due to active or timed-out background workflows.",
                started_at=started_at,
                completed_at=completed_at,
                events=collector.events,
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
        if timeout_seconds is not None or cancel_event is not None:
            def _run_with_release() -> Any:
                try:
                    return fn()
                finally:
                    if acquired_bg_permit:
                        _release_once()

            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(_run_with_release)
            submitted = True
            if acquired_bg_permit:
                future.add_done_callback(lambda _: _release_once())

            deadline = (
                time.monotonic() + timeout_seconds if timeout_seconds is not None else None
            )
            while True:
                if future.done():
                    break
                if cancel_event is not None and cancel_event.is_set():
                    executor.shutdown(wait=False, cancel_futures=True)
                    if acquired_bg_permit and future.cancelled():
                        _release_once()
                    completed_at = datetime.now(timezone.utc)
                    bg_running = not future.cancelled() and not future.done()
                    collector.record(
                        ExecutionEventType.TERMINATION,
                        timestamp=completed_at,
                        agent_id=agent_id,
                        parent_event_id=root_event.event_id,
                        status=ExecutionStatus.CANCELLED,
                        metadata={
                            "failure_reason": "execution_cancelled",
                            "background_may_still_be_running": bg_running,
                        },
                    )
                    return ExecutionResult(
                        execution_id=execution_id,
                        evaluation_id=evaluation_id,
                        scenario_id=scenario_id,
                        repetition_number=repetition_number,
                        agent_id=agent_id,
                        status=ExecutionStatus.CANCELLED,
                        error=f"{timeout_label} execution was cancelled.",
                        started_at=started_at,
                        completed_at=completed_at,
                        events=collector.events,
                        metadata={
                            "allow_side_effects": allow_side_effects,
                            "failure_reason": "execution_cancelled",
                            "background_may_still_be_running": bg_running,
                        },
                    )

                wait_slice = 0.02 if cancel_event is not None else timeout_seconds
                if deadline is not None and wait_slice is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        done: set[Any] = set()
                    else:
                        done, _ = wait([future], timeout=min(wait_slice, remaining))
                else:
                    done, _ = wait([future], timeout=wait_slice)

                if future in done:
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    executor.shutdown(wait=False, cancel_futures=True)
                    if acquired_bg_permit and future.cancelled():
                        _release_once()
                    completed_at = datetime.now(timezone.utc)
                    collector.record(
                        ExecutionEventType.TERMINATION,
                        timestamp=completed_at,
                        agent_id=agent_id,
                        parent_event_id=root_event.event_id,
                        status=ExecutionStatus.TIMED_OUT,
                        metadata={
                            "failure_reason": "soft_timeout",
                            "background_may_still_be_running": True,
                        },
                    )
                    return ExecutionResult(
                        execution_id=execution_id,
                        evaluation_id=evaluation_id,
                        scenario_id=scenario_id,
                        repetition_number=repetition_number,
                        agent_id=agent_id,
                        status=ExecutionStatus.TIMED_OUT,
                        error=(
                            f"{timeout_label} execution exceeded soft timeout of {timeout_seconds}s "
                            "(underlying execution may still be running)."
                        ),
                        started_at=started_at,
                        completed_at=completed_at,
                        events=collector.events,
                        metadata={
                            "allow_side_effects": allow_side_effects,
                            "failure_reason": "soft_timeout",
                            "background_may_still_be_running": True,
                        },
                    )
            executor.shutdown(wait=False)
            raw_output = future.result()
        else:
            raw_output = fn()

        output = raw_output if isinstance(raw_output, dict) else {"result": raw_output}
        completed_at = datetime.now(timezone.utc)
        collector.record(
            done_type,
            timestamp=completed_at,
            agent_id=agent_id,
            parent_event_id=root_event.event_id,
            status=ExecutionStatus.COMPLETED,
        )
        return ExecutionResult(
            execution_id=execution_id,
            evaluation_id=evaluation_id,
            scenario_id=scenario_id,
            repetition_number=repetition_number,
            agent_id=agent_id,
            status=ExecutionStatus.COMPLETED,
            output=output if capture_full_io else None,
            started_at=started_at,
            completed_at=completed_at,
            events=collector.events,
            metadata={"allow_side_effects": allow_side_effects, "output_available": True},
        )
    except CancelledError:
        completed_at = datetime.now(timezone.utc)
        collector.record(
            ExecutionEventType.TERMINATION,
            timestamp=completed_at,
            agent_id=agent_id,
            parent_event_id=root_event.event_id,
            status=ExecutionStatus.CANCELLED,
            metadata={"failure_reason": "execution_cancelled"},
        )
        return ExecutionResult(
            execution_id=execution_id,
            evaluation_id=evaluation_id,
            scenario_id=scenario_id,
            repetition_number=repetition_number,
            agent_id=agent_id,
            status=ExecutionStatus.CANCELLED,
            error=f"{timeout_label} execution was cancelled.",
            started_at=started_at,
            completed_at=completed_at,
            events=collector.events,
            metadata={
                "allow_side_effects": allow_side_effects,
                "failure_reason": "execution_cancelled",
            },
        )
    except Exception as exc:
        completed_at = datetime.now(timezone.utc)
        started_exec = execution_started[0] if execution_started else True
        failure_reason = "workflow_error" if started_exec else "runner_error"
        collector.record(
            fail_type,
            timestamp=completed_at,
            agent_id=agent_id,
            parent_event_id=root_event.event_id,
            status=ExecutionStatus.FAILED,
            metadata={"error": f"{type(exc).__name__}: {exc}", "failure_reason": failure_reason},
        )
        return ExecutionResult(
            execution_id=execution_id,
            evaluation_id=evaluation_id,
            scenario_id=scenario_id,
            repetition_number=repetition_number,
            agent_id=agent_id,
            status=ExecutionStatus.FAILED,
            error=f"{type(exc).__name__}: {exc}",
            started_at=started_at,
            completed_at=completed_at,
            events=collector.events,
            metadata={
                "allow_side_effects": allow_side_effects,
                "failure_reason": failure_reason,
            },
        )
    finally:
        if acquired_bg_permit and not submitted:
            _release_once()


def run_workflow(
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
    """Execute a compiled LangGraph workflow for a single scenario repetition.

    - ``timeout_seconds`` is a **soft timeout**: the runner stops waiting and returns
      ``TIMED_OUT``, while the underlying workflow may continue running.
    - Bounded execution capacity applies to concurrent timeout-enabled and
      cancellation-enabled executions (including those that complete within their
      timeout) to prevent unbounded background threads; when exhausted, ``FAILED``
      is returned.
    - ``allow_side_effects`` is passed in ``config["configurable"]["allow_side_effects"]``
      (default ``False``) as a cooperative workflow contract, not a technical sandbox.
    - ``None`` input fields are treated as unspecified and preserve ``initial_context``.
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

    execution_started = [False]
    collector = TraceCollector(request.execution_id, request.scenario_id, request.repetition_number)
    event_callback = ExecutionEventCallback(collector)

    def _invoke() -> Any:
        compiled = workflow if workflow is not None else load_workflow(config)
        filtered_input = {k: v for k, v in deepcopy(request.input).items() if v is not None}
        state: dict[str, Any] = {
            **deepcopy(request.context.initial_state),
            **filtered_input,
        }
        invoke_config: RunnableConfig = {
            "callbacks": [event_callback],
            "configurable": {
                "thread_id": request.context.session_id,
                "allow_side_effects": allow_side_effects,
            }
        }
        execution_started[0] = True
        return compiled.invoke(state, config=invoke_config)

    return execute_with_soft_timeout(
        _invoke,
        timeout_seconds=timeout_seconds,
        allow_side_effects=allow_side_effects,
        execution_id=request.execution_id,
        evaluation_id=request.evaluation_id,
        scenario_id=request.scenario_id,
        repetition_number=request.repetition_number,
        started_at=request.context.started_at,
        timeout_label="Workflow",
        cancel_event=cancel_event,
        execution_started=execution_started,
        trace_collector=collector,
        capture_full_io=capture_full_io,
    )
