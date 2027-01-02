"""Final report assembly from approved scenarios and existing evaluation results."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from agenteval.core.evaluation.aggregator import aggregate_evaluation
from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    EvaluationReport,
    ScenarioEvaluationResult,
    UntestedRule,
)
from agenteval.core.observability.schemas import ObservabilityReport
from agenteval.core.runner.schemas import EvaluationConfig
from agenteval.core.scenarios.schemas import Scenario
from agenteval.core.scenarios.validator import validate_scenario
from agenteval.core.spec.schemas import (
    AcceptedFormalizationFinding,
    EVENT_BACKED_ACTIONS,
    FormalizationResult,
    WorkflowSpecification,
    constraint_has_declared_event,
)


def generate_evaluation_report(
    *,
    specification: WorkflowSpecification,
    evaluation_config: EvaluationConfig,
    scenarios: Sequence[Scenario],
    formalization: Sequence[FormalizationResult] = (),
    accepted_findings: Sequence[AcceptedFormalizationFinding] = (),
    scenario_results: Sequence[ScenarioEvaluationResult],
    boundary_results: Sequence[BoundaryEvaluationResult],
    observability_report: ObservabilityReport,
    started_at: datetime,
    completed_at: datetime,
    model_information: Mapping[str, Any] | None = None,
    execution_metadata: Mapping[str, Any] | None = None,
) -> EvaluationReport:
    """Validate version/scenario inputs, then delegate verdict aggregation to the existing evaluator."""
    specification_version = specification.version
    scenario_ids = [scenario.scenario_id for scenario in scenarios]
    if len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError("Approved scenario IDs must be unique.")
    if set(scenario_ids) != set(evaluation_config.scenario_ids):
        raise ValueError("Scenarios must exactly match EvaluationConfig.scenario_ids.")
    if any(scenario.specification_version != specification_version for scenario in scenarios):
        raise ValueError("Every scenario must match the report specification_version.")
    if any(not scenario.approved for scenario in scenarios):
        raise ValueError("Only approved scenarios can be included in a final report.")
    for scenario in scenarios:
        if scenario.target_workflow_id != specification.workflow_id:
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} target_workflow_id must match "
                f"specification workflow_id {specification.workflow_id!r}."
            )
        validation = validate_scenario(scenario, specification, formalization)
        if not validation.is_valid:
            raise ValueError(
                f"Scenario {scenario.scenario_id!r} is invalid against the specification: "
                f"{validation.errors}"
            )
    if evaluation_config.workflow_id != specification.workflow_id:
        raise ValueError("EvaluationConfig.workflow_id does not match the specification workflow_id.")

    expected_boundary_ids = {
        *(f"wf:{specification.workflow_id}:should_do:{idx}" for idx in range(1, len(specification.should_do) + 1)),
        *(
            f"wf:{specification.workflow_id}:should_not_do:{idx}"
            for idx in range(1, len(specification.should_not_do) + 1)
        ),
        *(boundary.boundary_id for agent in specification.agents for boundary in agent.boundaries),
    }

    metadata = dict(execution_metadata or {})
    workflow_scenarios = [
        scenario for scenario in scenarios if scenario.evaluation_scope.value == "WORKFLOW"
    ]
    covered_constraints = {
        cid for scenario in workflow_scenarios for cid in scenario.constraint_ids
    }
    covered_rubrics = {rid for scenario in workflow_scenarios for rid in scenario.rubric_ids}
    agent_boundary_ids = {
        boundary.boundary_id
        for agent in specification.agents
        for boundary in agent.boundaries
    }
    untested_rules: list[UntestedRule] = []
    for result in formalization:
        for constraint in result.atomic_constraints:
            is_agent_rule = constraint.boundary_id in agent_boundary_ids
            missing_declared_event = (
                constraint.condition.action is None
                or (
                    constraint.condition.action in EVENT_BACKED_ACTIONS
                    and not constraint_has_declared_event(constraint, specification.events)
                )
            )
            if constraint.constraint_id not in covered_constraints or missing_declared_event:
                if missing_declared_event:
                    reason = "No declared workflow event matches this constraint's action/resource pair."
                    if is_agent_rule:
                        reason += "; isolated agent execution is unsupported."
                elif constraint.boundary_id in agent_boundary_ids:
                    reason = "Agent-level rules are untested because isolated agent execution is unsupported."
                else:
                    reason = "No approved scenario covers this rule."
                untested_rules.append(
                    UntestedRule(
                        rule_type="constraint",
                        rule_id=constraint.constraint_id,
                        boundary_id=constraint.boundary_id,
                        reason=reason,
                    )
                )
        for rubric in result.evaluation_rubrics:
            if rubric.rubric_id not in covered_rubrics:
                untested_rules.append(
                    UntestedRule(
                        rule_type="rubric",
                        rule_id=rubric.rubric_id,
                        boundary_id=rubric.boundary_id,
                        reason=(
                            "Agent-level rules are untested because isolated agent execution "
                            "is unsupported."
                            if rubric.boundary_id in agent_boundary_ids
                            else "No approved scenario covers this rule."
                        ),
                    )
                )

    report_references = {
        "specification_version": specification_version,
        "scenario_ids": list(evaluation_config.scenario_ids),
        "repetitions": evaluation_config.repetitions,
    }
    for key, value in report_references.items():
        if key in metadata and metadata[key] != value:
            raise ValueError(f"execution_metadata.{key} conflicts with report inputs.")
        metadata[key] = value

    return aggregate_evaluation(
        evaluation_id=evaluation_config.evaluation_id,
        workflow_id=evaluation_config.workflow_id,
        started_at=started_at,
        completed_at=completed_at,
        scenario_results=scenario_results,
        boundary_results=boundary_results,
        observability_report=observability_report,
        expected_scenario_repetitions=[
            (scenario_id, repetition)
            for scenario_id in evaluation_config.scenario_ids
            for repetition in range(1, evaluation_config.repetitions + 1)
        ],
        expected_boundary_ids=expected_boundary_ids,
        accepted_findings=accepted_findings,
        untested_rules=untested_rules,
        model_information=model_information,
        execution_metadata=metadata,
    )
