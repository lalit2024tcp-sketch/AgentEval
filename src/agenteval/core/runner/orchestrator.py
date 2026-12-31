import threading
from typing import Any

from langgraph.pregel import Pregel

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.runner.agent_runner import run_agent
from agenteval.core.runner.schemas import ExecutionResult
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
    capture_full_io: bool = False,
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
                capture_full_io=capture_full_io,
            )
        )
    return results
