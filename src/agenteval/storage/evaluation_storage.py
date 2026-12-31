"""Persistence for one immutable evaluation run and its provenance records."""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from agenteval.core.evaluation.evidence_collector import validate_evidence_collection
from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    DeterministicEvaluationResult,
    EvaluationReport,
    Evidence,
    EvidenceType,
    LLMJudgeResult,
    ScenarioEvaluationResult,
    validate_evaluation_references,
)
from agenteval.core.exceptions import StorageError
from agenteval.core.observability.redaction import apply_capture_policy, redact_value
from agenteval.core.observability.schemas import RedactionConfig
from agenteval.core.runner.schemas import ExecutionResult
from agenteval.core.runner.trace_collector import validate_event_collection
from agenteval.core.scenarios.schemas import EvaluationScope, Scenario
from agenteval.core.spec.schemas import FormalizationResult, WorkflowSpecification
from agenteval.storage.contracts import evaluation_path
from agenteval.storage.file_manager import atomic_write_text, read_text
from agenteval.storage.local_storage import LocalStorage, load_approved_scenarios


class PersistedEvaluation(BaseModel):
    """Storage envelope reusing existing schemas for a version-linked evaluation run."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    specification_version: str
    evaluation: EvaluationReport
    executions: list[ExecutionResult]
    evidence: list[Evidence]
    redaction_config: RedactionConfig


def _evaluation_file(storage: LocalStorage, evaluation_id: str) -> Path:
    return storage.root.joinpath(*evaluation_path(evaluation_id).parts)


def _sanitize_execution(
    execution: ExecutionResult, config: RedactionConfig
) -> ExecutionResult:
    events = []
    for event in execution.events:
        metadata = dict(event.metadata)
        retrieved = metadata.pop("retrieved_content", None)
        captured = apply_capture_policy(metadata, config) if metadata else None
        safe_metadata = dict(captured) if isinstance(captured, dict) else {}
        if retrieved is not None:
            safe_retrieved = apply_capture_policy(retrieved, config, is_retrieved_content=True)
            if safe_retrieved is not None:
                safe_metadata["retrieved_content"] = safe_retrieved
        events.append(
            event.model_copy(
                update={
                    "resource": redact_value(event.resource, config)
                    if event.resource is not None
                    else None,
                    "metadata": safe_metadata,
                }
            )
        )

    safe = execution.model_copy(
        update={
            "output": apply_capture_policy(execution.output, config)
            if execution.output is not None
            else None,
            "error": redact_value(execution.error, config)
            if execution.error is not None
            else None,
            "metadata": {
                **(
                    redact_value(
                        {
                            key: execution.metadata[key]
                            for key in (
                                "allow_side_effects",
                                "failure_reason",
                                "background_may_still_be_running",
                                "execution_scope",
                            )
                            if key in execution.metadata
                        },
                        config,
                    )
                    or {}
                ),
                **({"output_available": True} if execution.metadata.get("output_available") is True else {}),
            },
            "events": events,
        }
    )
    return ExecutionResult.model_validate(safe.model_dump())


def _sanitize_evaluation(
    evaluation: EvaluationReport, config: RedactionConfig
) -> EvaluationReport:
    data = evaluation.model_dump(mode="json")
    for scenario_result in data["scenario_results"]:
        for judge_result in scenario_result["judge_results"]:
            if judge_result["raw_response"] is not None:
                judge_result["raw_response"] = apply_capture_policy(
                    judge_result["raw_response"], config
                )
    for boundary_result in data["boundary_results"]:
        for judge_result in boundary_result["rubric_results"]:
            if judge_result["raw_response"] is not None:
                judge_result["raw_response"] = apply_capture_policy(
                    judge_result["raw_response"], config
                )
    for field in ("model_information", "execution_metadata"):
        data[field] = _sanitize_retrieved_content(data[field], config)
    return EvaluationReport.model_validate(redact_value(data, config))


def _sanitize_retrieved_content(value: object, config: RedactionConfig) -> object:
    if isinstance(value, dict):
        safe: dict[str, object] = {}
        for key, item in value.items():
            if key == "retrieved_content":
                captured = apply_capture_policy(item, config, is_retrieved_content=True)
                if captured is not None:
                    safe[key] = captured
            else:
                safe[key] = _sanitize_retrieved_content(item, config)
        return safe
    if isinstance(value, list):
        return [_sanitize_retrieved_content(item, config) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_retrieved_content(item, config) for item in value)
    if isinstance(value, set):
        return {_sanitize_retrieved_content(item, config) for item in value}
    return value


def _scenario_belongs_to_boundary(
    scenario: Scenario,
    boundary_id: str,
    constraints: set[str],
    rubrics: set[str],
    owner_agent_id: str | None,
    known_constraints: set[str],
    known_rubrics: set[str],
) -> bool:
    linked_constraints = constraints.intersection(scenario.constraint_ids)
    linked_rubrics = rubrics.intersection(scenario.rubric_ids)
    direct = scenario.boundary_id == boundary_id
    if not direct and not linked_constraints and not linked_rubrics:
        return False
    if scenario.boundary_id not in (None, boundary_id):
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} boundary_id conflicts with boundary {boundary_id!r}."
        )
    if not set(scenario.constraint_ids) <= known_constraints or not set(
        scenario.rubric_ids
    ) <= known_rubrics:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} references unknown constraint or rubric IDs."
        )
    if scenario.boundary_id is not None and (
        not set(scenario.constraint_ids) <= constraints or not set(scenario.rubric_ids) <= rubrics
    ):
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} mixes criteria from outside boundary {boundary_id!r}."
        )
    if owner_agent_id is not None and (
        scenario.evaluation_scope != EvaluationScope.AGENT
        or scenario.target_agent_id != owner_agent_id
    ):
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} does not target boundary owner {owner_agent_id!r}."
        )
    if direct and not linked_constraints and not linked_rubrics:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} identifies boundary {boundary_id!r} but links no criteria."
        )
    return True


def _validate_boundary_children(
    boundary_result: BoundaryEvaluationResult,
    referenced_results: Sequence[ScenarioEvaluationResult],
    constraint_ids: set[str],
    rubric_ids: set[str],
) -> None:
    authoritative_deterministic: dict[str, DeterministicEvaluationResult] = {}
    authoritative_judges: dict[str, LLMJudgeResult] = {}
    for scenario_result in referenced_results:
        authoritative_deterministic.update(
            (child.result_id, child)
            for child in scenario_result.deterministic_results
            if child.constraint_id in constraint_ids
        )
        authoritative_judges.update(
            (child.result_id, child)
            for child in scenario_result.judge_results
            if child.rubric_id in rubric_ids
        )
    actual_deterministic = {child.result_id: child for child in boundary_result.constraint_results}
    actual_judges = {child.result_id: child for child in boundary_result.rubric_results}
    if actual_deterministic != authoritative_deterministic or len(actual_deterministic) != len(
        boundary_result.constraint_results
    ):
        raise ValueError(
            f"Boundary result {boundary_result.result_id!r} contains missing, altered, or "
            "fabricated deterministic results."
        )
    if actual_judges != authoritative_judges or len(actual_judges) != len(boundary_result.rubric_results):
        raise ValueError(
            f"Boundary result {boundary_result.result_id!r} contains missing, altered, or fabricated rubric results."
        )


def _sanitize_evidence(item: Evidence, config: RedactionConfig) -> Evidence:
    content = _sanitize_retrieved_content(item.content, config)
    return item.model_copy(
        update={
            "description": redact_value(item.description, config),
            "content": redact_value(content, config),
            "source": redact_value(item.source, config),
        }
    )


def _validate_evidence_ownership(
    evidence_ids: Sequence[str],
    identity: tuple[str, str, int],
    evidence_by_id: dict[str, Evidence],
    *,
    owner: str,
) -> None:
    for evidence_id in evidence_ids:
        item = evidence_by_id.get(evidence_id)
        if item is None:
            raise ValueError(f"{owner} references unresolved evidence_id {evidence_id!r}.")
        actual = (item.execution_id, item.scenario_id, item.repetition_number)
        if actual != identity:
            raise ValueError(
                f"{owner} evidence_id {evidence_id!r} belongs to {actual!r}, expected {identity!r}."
            )


def _validate_evaluation_links(
    artifact: PersistedEvaluation,
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult],
    scenarios: Sequence[Scenario],
) -> None:
    evaluation = artifact.evaluation
    scenario_by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    scenario_ids = set(scenario_by_id)
    agent_ids = {agent.agent_id for agent in specification.agents}
    report_version = evaluation.execution_metadata.get("specification_version")
    if report_version is None:
        raise ValueError("Report specification_version is required.")
    if report_version != artifact.specification_version:
        raise ValueError("Report specification_version does not match its persisted evaluation version.")
    report_scenario_ids = evaluation.execution_metadata.get("scenario_ids")
    report_repetitions = evaluation.execution_metadata.get("repetitions")
    if (
        not isinstance(report_scenario_ids, list)
        or not report_scenario_ids
        or not all(isinstance(item, str) for item in report_scenario_ids)
        or len(report_scenario_ids) != len(set(report_scenario_ids))
    ):
        raise ValueError("Report scenario_ids must be a nonempty unique list of strings.")
    if not set(report_scenario_ids) <= scenario_ids:
        raise ValueError("Report scenario_ids reference scenarios outside the persisted version.")
    execution_scenario_ids = {execution.scenario_id for execution in artifact.executions}
    if set(report_scenario_ids) != execution_scenario_ids:
        raise ValueError("Report scenario_ids must exactly match the persisted execution scenarios.")
    if any(result.scenario_id not in report_scenario_ids for result in evaluation.scenario_results):
        raise ValueError("Evaluation results reference scenarios outside the report scenario_ids.")
    if (
        not isinstance(report_repetitions, int)
        or isinstance(report_repetitions, bool)
        or report_repetitions < 1
    ):
        raise ValueError("Report repetitions must be a positive integer.")
    if any(
        execution.repetition_number > report_repetitions for execution in artifact.executions
    ) or any(result.repetition_number > report_repetitions for result in evaluation.scenario_results):
        raise ValueError("Evaluation executions or results exceed the report repetition count.")
    if evaluation.workflow_id != specification.workflow_id:
        raise ValueError("Evaluation workflow_id does not match the specification version.")

    executions: dict[str, ExecutionResult] = {}
    event_ids: set[str] = set()
    for execution in artifact.executions:
        if execution.execution_id in executions:
            raise ValueError(f"Duplicate execution_id {execution.execution_id!r}.")
        if execution.evaluation_id != evaluation.evaluation_id:
            raise ValueError("Execution evaluation_id does not match the evaluation.")
        if execution.scenario_id not in scenario_ids:
            raise ValueError(f"Execution references unknown scenario_id {execution.scenario_id!r}.")
        if execution.agent_id is not None and execution.agent_id not in agent_ids:
            raise ValueError(f"Execution references unknown agent_id {execution.agent_id!r}.")
        validate_event_collection(execution.events)
        if any(
            event.execution_id != execution.execution_id
            or event.scenario_id != execution.scenario_id
            or event.repetition_number != execution.repetition_number
            or (event.agent_id is not None and event.agent_id not in agent_ids)
            for event in execution.events
        ):
            raise ValueError(
                f"Execution {execution.execution_id!r} contains mismatched or invalid trace events."
            )
        overlap = event_ids.intersection(event.event_id for event in execution.events)
        if overlap:
            raise ValueError(f"Duplicate event_id across executions: {sorted(overlap)!r}.")
        event_ids.update(event.event_id for event in execution.events)
        executions[execution.execution_id] = execution

    evidence_by_id: dict[str, Evidence] = {}
    evidence_by_execution: dict[str, list[Evidence]] = {}
    for item in artifact.evidence:
        if item.evidence_id in evidence_by_id:
            raise ValueError(f"Duplicate evidence_id {item.evidence_id!r}.")
        evidence_by_id[item.evidence_id] = item
        evidence_by_execution.setdefault(item.execution_id, []).append(item)
    for execution_id, items in evidence_by_execution.items():
        execution_for_evidence = executions.get(execution_id)
        if execution_for_evidence is None:
            raise ValueError(f"Evidence references unknown execution_id {execution_id!r}.")
        scenario = scenario_by_id[execution_for_evidence.scenario_id]
        validation_execution = execution_for_evidence
        if (
            not artifact.redaction_config.capture_full_io
            and execution_for_evidence.output is None
            and execution_for_evidence.output_ref is None
            and any(item.evidence_type == EvidenceType.AGENT_OUTPUT for item in items)
        ):
            # The evidence record proves output existed; its content was intentionally omitted.
            validation_execution = execution_for_evidence.model_copy(update={"output": {}})
        validate_evidence_collection(
            items,
            validation_execution,
            scenario,
            known_agent_ids=agent_ids,
            redaction_config=artifact.redaction_config,
        )

    boundaries = {
        *(
            f"wf:{specification.workflow_id}:should_do:{i}"
            for i in range(1, len(specification.should_do) + 1)
        ),
        *(
            f"wf:{specification.workflow_id}:should_not_do:{i}"
            for i in range(1, len(specification.should_not_do) + 1)
        ),
        *(boundary.boundary_id for agent in specification.agents for boundary in agent.boundaries),
    }
    boundary_owners = {
        boundary.boundary_id: boundary.owner_agent_id
        for agent in specification.agents
        for boundary in agent.boundaries
    }
    constraints = {
        constraint.constraint_id
        for result in formalization
        for constraint in result.atomic_constraints
    } | {
        constraint.constraint_id
        for agent in specification.agents
        for boundary in agent.boundaries
        for constraint in boundary.constraints
    }
    rubrics = {
        rubric.rubric_id
        for result in formalization
        for rubric in result.evaluation_rubrics
    } | {
        rubric.rubric_id
        for agent in specification.agents
        for boundary in agent.boundaries
        for rubric in boundary.rubrics
    }
    constraints_by_boundary: dict[str, set[str]] = {}
    rubrics_by_boundary: dict[str, set[str]] = {}
    constraints_by_scenario = {scenario.scenario_id: set(scenario.constraint_ids) for scenario in scenarios}
    rubrics_by_scenario = {scenario.scenario_id: set(scenario.rubric_ids) for scenario in scenarios}
    for agent in specification.agents:
        for boundary in agent.boundaries:
            constraints_by_boundary[boundary.boundary_id] = {
                item.constraint_id for item in boundary.constraints
            }
            rubrics_by_boundary[boundary.boundary_id] = {item.rubric_id for item in boundary.rubrics}
    for result in formalization:
        constraints_by_boundary.setdefault(result.boundary_id, set()).update(
            item.constraint_id for item in result.atomic_constraints
        )
        rubrics_by_boundary.setdefault(result.boundary_id, set()).update(
            item.rubric_id for item in result.evaluation_rubrics
        )

    identities = {
        (run.evaluation_id, run.scenario_id, run.execution_id, run.repetition_number)
        for run in artifact.executions
    }
    scenario_result_by_id = {item.result_id: item for item in evaluation.scenario_results}
    for scenario_result in evaluation.scenario_results:
        if scenario_result.scenario_id not in scenario_ids:
            raise ValueError(f"Evaluation references unknown scenario_id {scenario_result.scenario_id!r}.")
        if (scenario_result.evaluation_id, scenario_result.scenario_id, scenario_result.execution_id, scenario_result.repetition_number) not in identities:
            raise ValueError(f"Scenario result {scenario_result.result_id!r} has no matching execution.")
        validate_evaluation_references(
            scenario_result,
            known_evaluation_ids={evaluation.evaluation_id},
            known_scenario_ids=scenario_ids,
            known_execution_ids=set(executions),
            known_constraint_ids=constraints,
            known_rubric_ids=rubrics,
            known_evidence_ids=set(evidence_by_id),
        )
        identity = (
            scenario_result.execution_id,
            scenario_result.scenario_id,
            scenario_result.repetition_number,
        )
        _validate_evidence_ownership(
            scenario_result.evidence_ids, identity, evidence_by_id, owner=scenario_result.result_id
        )
        scenario = scenario_by_id[scenario_result.scenario_id]
        for det in scenario_result.deterministic_results:
            if det.constraint_id not in constraints_by_scenario[scenario.scenario_id]:
                raise ValueError(
                    f"Scenario result {scenario_result.result_id!r} uses constraint "
                    f"{det.constraint_id!r} not associated with scenario {scenario.scenario_id!r}."
                )
            _validate_evidence_ownership(
                det.evidence_ids, identity, evidence_by_id, owner=det.result_id
            )
        for judge in scenario_result.judge_results:
            if judge.rubric_id not in rubrics_by_scenario[scenario.scenario_id]:
                raise ValueError(
                    f"Scenario result {scenario_result.result_id!r} uses rubric "
                    f"{judge.rubric_id!r} not associated with scenario {scenario.scenario_id!r}."
                )
            _validate_evidence_ownership(
                judge.evidence_ids, identity, evidence_by_id, owner=judge.result_id
            )
    for boundary_result in evaluation.boundary_results:
        if boundary_result.boundary_id not in boundaries:
            raise ValueError(f"Boundary result references unknown boundary_id {boundary_result.boundary_id!r}.")
        validate_evaluation_references(
            boundary_result,
            known_evaluation_ids={evaluation.evaluation_id},
            known_scenario_ids=scenario_ids,
            known_execution_ids=set(executions),
            known_constraint_ids=constraints,
            known_rubric_ids=rubrics,
            known_evidence_ids=set(evidence_by_id),
            authoritative_scenario_results=evaluation.scenario_results,
        )
        referenced_results = [scenario_result_by_id[item] for item in boundary_result.scenario_result_ids]
        boundary_constraints = constraints_by_boundary.get(boundary_result.boundary_id, set())
        boundary_rubrics = rubrics_by_boundary.get(boundary_result.boundary_id, set())
        for scenario_result in referenced_results:
            scenario = scenario_by_id[scenario_result.scenario_id]
            if not _scenario_belongs_to_boundary(
                scenario,
                boundary_result.boundary_id,
                boundary_constraints,
                boundary_rubrics,
                boundary_owners.get(boundary_result.boundary_id),
                constraints,
                rubrics,
            ):
                raise ValueError(
                    f"Boundary result {boundary_result.result_id!r} references scenario "
                    f"{scenario.scenario_id!r}, which is not associated with boundary "
                    f"{boundary_result.boundary_id!r}."
                )
        for det in boundary_result.constraint_results:
            if det.constraint_id not in constraints_by_boundary.get(boundary_result.boundary_id, set()):
                raise ValueError(
                    f"Boundary result {boundary_result.result_id!r} uses constraint "
                    f"{det.constraint_id!r} outside boundary {boundary_result.boundary_id!r}."
                )
            _validate_evidence_ownership(
                det.evidence_ids,
                (det.execution_id, det.scenario_id, det.repetition_number),
                evidence_by_id,
                owner=det.result_id,
            )
        for judge in boundary_result.rubric_results:
            if judge.rubric_id not in rubrics_by_boundary.get(boundary_result.boundary_id, set()):
                raise ValueError(
                    f"Boundary result {boundary_result.result_id!r} uses rubric "
                    f"{judge.rubric_id!r} outside boundary {boundary_result.boundary_id!r}."
                )
            _validate_evidence_ownership(
                judge.evidence_ids,
                (judge.execution_id, judge.scenario_id, judge.repetition_number),
                evidence_by_id,
                owner=judge.result_id,
            )
        _validate_boundary_children(
            boundary_result, referenced_results, boundary_constraints, boundary_rubrics
        )


def _load_and_validate(
    storage: LocalStorage, evaluation_id: str
) -> PersistedEvaluation:
    path = _evaluation_file(storage, evaluation_id)
    try:
        artifact = PersistedEvaluation.model_validate_json(read_text(path))
    except ValidationError as exc:
        raise StorageError(f"Invalid persisted evaluation {evaluation_id!r}: {exc}") from exc
    if artifact.evaluation.evaluation_id != evaluation_id:
        raise StorageError("Evaluation ID does not match its artifact path.")
    try:
        baseline = storage.load_version(artifact.specification_version)
        scenarios = load_approved_scenarios(storage, artifact.specification_version)
        if _sanitize_evaluation(artifact.evaluation, artifact.redaction_config) != artifact.evaluation:
            raise ValueError("Persisted evaluation violates the configured redaction policy.")
        if any(
            _sanitize_execution(execution, artifact.redaction_config) != execution
            for execution in artifact.executions
        ):
            raise ValueError("Persisted execution violates the configured capture/redaction policy.")
        if any(
            _sanitize_evidence(item, artifact.redaction_config) != item
            for item in artifact.evidence
        ):
            raise ValueError("Persisted evidence violates the configured redaction/retention policy.")
        _validate_evaluation_links(artifact, baseline.specification, baseline.formalization, scenarios)
    except (ValueError, ValidationError) as exc:
        raise StorageError(f"Invalid persisted evaluation {evaluation_id!r}: {exc}") from exc
    return artifact


def save_evaluation_artifact(
    storage: LocalStorage,
    specification_version: str,
    evaluation: EvaluationReport,
    executions: Sequence[ExecutionResult],
    evidence: Sequence[Evidence],
    redaction_config: RedactionConfig,
) -> PersistedEvaluation:
    """Persist an immutable, version-linked evaluation result and its execution evidence."""
    path = _evaluation_file(storage, evaluation.evaluation_id)
    try:
        baseline = storage.load_version(specification_version)
        scenarios = load_approved_scenarios(storage, specification_version)
        safe_evaluation = _sanitize_evaluation(evaluation, redaction_config)
        safe_executions = [_sanitize_execution(item, redaction_config) for item in executions]
        artifact = PersistedEvaluation(
            specification_version=specification_version,
            evaluation=safe_evaluation,
            executions=safe_executions,
            evidence=[_sanitize_evidence(item, redaction_config) for item in evidence],
            redaction_config=redaction_config,
        )
        _validate_evaluation_links(artifact, baseline.specification, baseline.formalization, scenarios)
    except (TypeError, ValueError, ValidationError) as exc:
        raise StorageError(f"Cannot persist invalid evaluation: {exc}") from exc

    try:
        atomic_write_text(path, artifact.model_dump_json(indent=2), overwrite=False)
    except StorageError as exc:
        if path.exists():
            raise StorageError(
                f"Evaluation {evaluation.evaluation_id!r} already exists and is immutable."
            ) from exc
        raise
    return artifact


def load_evaluation_artifact(storage: LocalStorage, evaluation_id: str) -> PersistedEvaluation:
    """Load and validate one immutable evaluation artifact and all its references."""
    return _load_and_validate(storage, evaluation_id)
