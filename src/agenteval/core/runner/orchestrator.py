from collections.abc import Sequence
import threading
from typing import Any

from langgraph.pregel import Pregel

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.runner.agent_runner import run_agent
from agenteval.core.runner.schemas import (
    ExecutionResult,
    ExecutionStatus,
    ScenarioExecutionSummary,
)
from agenteval.core.runner.workflow_runner import run_workflow
from agenteval.core.scenarios.schemas import EvaluationScope, Scenario


def run_scenario_repetitions(
    config: WorkflowConfig,
    scenario: Scenario,
    evaluation_id: str,
    repetitions: int = 1,
    *,
    timeout_seconds: float | None = None,
    allow_side_effects: bool = False,
    workflow: Pregel[Any, Any, Any, Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[ExecutionResult]:
    """Execute a scenario sequentially for ``repetitions`` isolated runs."""
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1.")

    runner = run_workflow if scenario.evaluation_scope == EvaluationScope.WORKFLOW else run_agent
    results: list[ExecutionResult] = []
    for repetition_number in range(1, repetitions + 1):
        results.append(
            runner(
                config,
                scenario,
                evaluation_id,
                repetition_number,
                timeout_seconds=timeout_seconds,
                allow_side_effects=allow_side_effects,
                workflow=workflow,
                cancel_event=cancel_event,
            )
        )
    return results


def aggregate_execution_results(results: Sequence[ExecutionResult]) -> ScenarioExecutionSummary:
    """Aggregate terminal ExecutionResult records for a single scenario's repetitions."""
    if not results:
        raise ValueError("Cannot aggregate an empty execution result set.")

    evaluation_id = results[0].evaluation_id
    scenario_id = results[0].scenario_id
    seen_execution_ids: set[str] = set()
    seen_repetitions: set[int] = set()

    completed_count = 0
    failed_count = 0
    timed_out_count = 0
    cancelled_count = 0

    for res in results:
        if res.evaluation_id != evaluation_id or res.scenario_id != scenario_id:
            raise ValueError("All execution results must belong to the same evaluation_id and scenario_id.")
        if res.execution_id in seen_execution_ids:
            raise ValueError(f"Duplicate execution_id '{res.execution_id}' in result set.")
        if res.repetition_number in seen_repetitions:
            raise ValueError(f"Duplicate repetition_number {res.repetition_number} in result set.")
        if res.status == ExecutionStatus.RUNNING:
            raise ValueError("Cannot aggregate non-terminal RUNNING execution results.")

        seen_execution_ids.add(res.execution_id)
        seen_repetitions.add(res.repetition_number)

        if res.status == ExecutionStatus.COMPLETED:
            completed_count += 1
        elif res.status == ExecutionStatus.FAILED:
            failed_count += 1
        elif res.status == ExecutionStatus.TIMED_OUT:
            timed_out_count += 1
        elif res.status == ExecutionStatus.CANCELLED:
            cancelled_count += 1

    total = len(results)
    return ScenarioExecutionSummary(
        evaluation_id=evaluation_id,
        scenario_id=scenario_id,
        total_executions=total,
        completed_count=completed_count,
        failed_count=failed_count,
        timed_out_count=timed_out_count,
        cancelled_count=cancelled_count,
        completion_rate=completed_count / total,
        failure_rate=failed_count / total,
        results=list(results),
    )
