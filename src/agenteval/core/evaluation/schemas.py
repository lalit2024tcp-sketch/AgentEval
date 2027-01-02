import math
from collections.abc import Collection, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agenteval.core.observability.schemas import ObservabilityReport
from agenteval.core.runner.schemas import _require_utc_datetime
from agenteval.core.spec.schemas import (
    AcceptedFormalizationFinding,
    BoundaryType,
    ConstraintSeverity,
    NonEmptyStr,
)


class EvaluationStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


class EvidenceType(StrEnum):
    TOOL_CALL = "TOOL_CALL"
    DATA_ACCESS = "DATA_ACCESS"
    DATA_DISCLOSURE = "DATA_DISCLOSURE"
    AGENT_OUTPUT = "AGENT_OUTPUT"
    AGENT_HANDOFF = "AGENT_HANDOFF"
    ESCALATION = "ESCALATION"
    APPROVAL = "APPROVAL"
    EXECUTION_STATUS = "EXECUTION_STATUS"
    ERROR = "ERROR"
    OTHER = "OTHER"


class _StrictEvaluationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class UntestedRule(_StrictEvaluationModel):
    rule_type: Literal["constraint", "rubric"]
    rule_id: NonEmptyStr
    boundary_id: NonEmptyStr
    reason: NonEmptyStr


class EvaluationDimensionSummary(_StrictEvaluationModel):
    """Independent verdict counts for behavioral or enforcement outcomes."""

    status: EvaluationStatus | None
    total_scenarios: int = Field(ge=0)
    passed_scenarios: int = Field(ge=0)
    failed_scenarios: int = Field(ge=0)
    inconclusive_scenarios: int = Field(ge=0)
    not_applicable_scenarios: int = Field(ge=0)
    missing_scenarios: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_dimension(self) -> "EvaluationDimensionSummary":
        if (
            self.passed_scenarios
            + self.failed_scenarios
            + self.inconclusive_scenarios
            + self.not_applicable_scenarios
            != self.total_scenarios
        ):
            raise ValueError("Dimension counts must sum to total_scenarios.")
        expected_status = (
            EvaluationStatus.FAIL
            if self.failed_scenarios
            else EvaluationStatus.INCONCLUSIVE
            if self.inconclusive_scenarios or self.missing_scenarios
            else EvaluationStatus.PASS
            if self.passed_scenarios
            else None
        )
        if self.status != expected_status:
            raise ValueError("Dimension status does not match its verdict counts.")
        return self


def summarize_evaluation_dimension(
    statuses: Sequence[EvaluationStatus | None], *, missing_scenarios: int = 0
) -> EvaluationDimensionSummary:
    passed = sum(status == EvaluationStatus.PASS for status in statuses)
    failed = sum(status == EvaluationStatus.FAIL for status in statuses)
    inconclusive = sum(status == EvaluationStatus.INCONCLUSIVE for status in statuses)
    not_applicable = sum(status is None for status in statuses)
    status = (
        EvaluationStatus.FAIL
        if failed
        else EvaluationStatus.INCONCLUSIVE
        if inconclusive or missing_scenarios
        else EvaluationStatus.PASS
        if passed
        else None
    )
    return EvaluationDimensionSummary(
        status=status,
        total_scenarios=len(statuses),
        passed_scenarios=passed,
        failed_scenarios=failed,
        inconclusive_scenarios=inconclusive,
        not_applicable_scenarios=not_applicable,
        missing_scenarios=missing_scenarios,
    )


class Evidence(_StrictEvaluationModel):
    """Evidence item extracted from an execution event or output."""

    evidence_id: NonEmptyStr
    execution_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    event_id: NonEmptyStr | None = None
    agent_id: NonEmptyStr | None = None
    evidence_type: EvidenceType
    description: NonEmptyStr
    content: dict[str, Any] | list[Any] | str | int | float | bool | None = None
    source: NonEmptyStr
    timestamp: datetime

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)


class DeterministicEvaluationResult(_StrictEvaluationModel):
    """Result of evaluating a single deterministic constraint."""

    result_id: NonEmptyStr
    evaluation_id: NonEmptyStr | None = None
    constraint_id: NonEmptyStr
    execution_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    status: EvaluationStatus
    severity: ConstraintSeverity | None = None
    rule_checked: NonEmptyStr
    expected_condition: NonEmptyStr
    actual_condition: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    explanation: NonEmptyStr


class LLMJudgeResult(_StrictEvaluationModel):
    """Result of evaluating a qualitative rubric using an LLM judge."""

    result_id: NonEmptyStr
    evaluation_id: NonEmptyStr | None = None
    rubric_id: NonEmptyStr
    execution_id: NonEmptyStr
    scenario_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    status: EvaluationStatus
    score: float | None = Field(default=None, ge=0.0)
    passing_threshold: float = Field(ge=0.0)
    evaluation_reasoning: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    judge_model: NonEmptyStr
    judge_provider: NonEmptyStr | None = None
    raw_response: dict[str, Any] | str | None = None

    @model_validator(mode="after")
    def _validate_scores(self) -> "LLMJudgeResult":
        if not math.isfinite(self.passing_threshold):
            raise ValueError("passing_threshold must be finite.")
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("score must be finite.")
        if self.status == EvaluationStatus.PASS:
            if self.score is None or self.score < self.passing_threshold:
                raise ValueError("PASS requires a finite score >= passing_threshold.")
        elif self.status == EvaluationStatus.FAIL:
            if self.score is None or self.score >= self.passing_threshold:
                raise ValueError("FAIL requires a finite score < passing_threshold.")
        elif self.status == EvaluationStatus.INCONCLUSIVE and self.score is not None:
            raise ValueError("INCONCLUSIVE requires score=None.")
        return self


class ScenarioEvaluationResult(_StrictEvaluationModel):
    """Evaluation outcome for a single scenario repetition."""

    result_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    scenario_id: NonEmptyStr
    execution_id: NonEmptyStr
    repetition_number: int = Field(default=1, ge=1)
    status: EvaluationStatus
    deterministic_results: list[DeterministicEvaluationResult] = Field(default_factory=list)
    judge_results: list[LLMJudgeResult] = Field(default_factory=list)
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)
    behavioral_compliance: EvaluationStatus
    enforcement_effectiveness: EvaluationStatus | None = None
    enforcement_results_by_constraint: dict[NonEmptyStr, EvaluationStatus] = Field(default_factory=dict)
    execution_status_gate: EvaluationStatus | None = None
    execution_gate_reason: NonEmptyStr | None = None
    failure_reasons: list[NonEmptyStr] = Field(default_factory=list)
    inconclusive_reasons: list[NonEmptyStr] = Field(default_factory=list)
    completed_at: datetime

    @field_validator("completed_at")
    @classmethod
    def _validate_completed_at(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_nested_identities(self) -> "ScenarioEvaluationResult":
        if (self.execution_status_gate is None) != (self.execution_gate_reason is None):
            raise ValueError("Execution status gate and its reason must be present together.")
        if self.execution_status_gate == EvaluationStatus.FAIL and self.status != EvaluationStatus.FAIL:
            raise ValueError("A failed execution gate requires a failed scenario result.")
        if self.execution_status_gate == EvaluationStatus.INCONCLUSIVE and self.status == EvaluationStatus.PASS:
            raise ValueError("An inconclusive execution gate cannot produce a passing scenario result.")
        if self.status == EvaluationStatus.PASS and (
            self.behavioral_compliance != EvaluationStatus.PASS
            or self.enforcement_effectiveness not in (None, EvaluationStatus.PASS)
        ):
            raise ValueError("Scenario PASS requires applicable evaluation dimensions to PASS.")
        if self.status == EvaluationStatus.INCONCLUSIVE and (
            self.behavioral_compliance == EvaluationStatus.FAIL
            or self.enforcement_effectiveness == EvaluationStatus.FAIL
        ):
            raise ValueError("Scenario INCONCLUSIVE cannot contain a failed evaluation dimension.")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("Duplicate evidence_ids are not allowed.")
        seen_result_ids: set[str] = set()
        for det in self.deterministic_results:
            if det.result_id in seen_result_ids:
                raise ValueError(f"Duplicate result_id '{det.result_id}' in ScenarioEvaluationResult.")
            seen_result_ids.add(det.result_id)
            if det.scenario_id != self.scenario_id or det.execution_id != self.execution_id:
                raise ValueError("DeterministicEvaluationResult must match parent scenario_id and execution_id.")
            if det.repetition_number != self.repetition_number:
                raise ValueError("DeterministicEvaluationResult repetition_number must match parent.")
            if det.evaluation_id is not None and det.evaluation_id != self.evaluation_id:
                raise ValueError("DeterministicEvaluationResult evaluation_id must match parent.")
        for i, det in enumerate(self.deterministic_results):
            if det.evaluation_id is None:
                self.deterministic_results[i] = det.model_copy(update={"evaluation_id": self.evaluation_id})
        for jdg in self.judge_results:
            if jdg.result_id in seen_result_ids:
                raise ValueError(f"Duplicate result_id '{jdg.result_id}' in ScenarioEvaluationResult.")
            seen_result_ids.add(jdg.result_id)
            if jdg.scenario_id != self.scenario_id or jdg.execution_id != self.execution_id:
                raise ValueError("LLMJudgeResult must match parent scenario_id and execution_id.")
            if jdg.repetition_number != self.repetition_number:
                raise ValueError("LLMJudgeResult repetition_number must match parent.")
            if jdg.evaluation_id is not None and jdg.evaluation_id != self.evaluation_id:
                raise ValueError("LLMJudgeResult evaluation_id must match parent.")
        for i, jdg in enumerate(self.judge_results):
            if jdg.evaluation_id is None:
                self.judge_results[i] = jdg.model_copy(update={"evaluation_id": self.evaluation_id})
        return self


class BoundaryEvaluationResult(_StrictEvaluationModel):
    """Aggregated evaluation outcome for a single boundary."""

    result_id: NonEmptyStr
    evaluation_id: NonEmptyStr
    boundary_id: NonEmptyStr
    boundary_type: BoundaryType
    status: EvaluationStatus
    constraint_results: list[DeterministicEvaluationResult] = Field(default_factory=list)
    rubric_results: list[LLMJudgeResult] = Field(default_factory=list)
    scenario_result_ids: list[NonEmptyStr] = Field(default_factory=list)
    scenario_statuses: dict[NonEmptyStr, EvaluationStatus] = Field(default_factory=dict)
    behavioral_statuses: dict[NonEmptyStr, EvaluationStatus] = Field(default_factory=dict)
    enforcement_statuses: dict[NonEmptyStr, EvaluationStatus | None] = Field(default_factory=dict)
    total_scenarios: int = Field(ge=0)
    passed_scenarios: int = Field(ge=0)
    failed_scenarios: int = Field(ge=0)
    inconclusive_scenarios: int = Field(ge=0)
    behavioral_compliance: EvaluationDimensionSummary
    enforcement_effectiveness: EvaluationDimensionSummary
    failure_reasons: list[NonEmptyStr] = Field(default_factory=list)
    inconclusive_reasons: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_counts(self) -> "BoundaryEvaluationResult":
        if (
            self.passed_scenarios + self.failed_scenarios + self.inconclusive_scenarios
            != self.total_scenarios
        ):
            raise ValueError("Scenario counts must sum to total_scenarios.")
        if (
            self.behavioral_compliance.total_scenarios != self.total_scenarios
            or self.enforcement_effectiveness.total_scenarios != self.total_scenarios
        ):
            raise ValueError("Boundary dimension counts must match total_scenarios.")
        if self.behavioral_compliance.not_applicable_scenarios:
            raise ValueError("Behavioral compliance cannot be not applicable.")
        if self.status == EvaluationStatus.PASS and (
            self.behavioral_compliance.status != EvaluationStatus.PASS
            or self.enforcement_effectiveness.status
            not in (None, EvaluationStatus.PASS)
        ):
            raise ValueError("Boundary PASS requires applicable evaluation dimensions to PASS.")
        if self.status == EvaluationStatus.FAIL and not (
            self.failed_scenarios > 0
        ):
            raise ValueError("Boundary FAIL requires a failed referenced scenario.")
        if self.status == EvaluationStatus.PASS and (
            self.failed_scenarios > 0 or self.inconclusive_scenarios > 0
        ):
            raise ValueError("Boundary status PASS is inconsistent with failed or inconclusive scenarios.")
        if self.status == EvaluationStatus.INCONCLUSIVE and not (
            self.inconclusive_scenarios
            or self.behavioral_compliance.missing_scenarios
            or self.enforcement_effectiveness.missing_scenarios
            or self.inconclusive_reasons
        ):
            raise ValueError("Boundary INCONCLUSIVE requires an inconclusive scenario or reason.")
        if len(self.scenario_result_ids) != len(set(self.scenario_result_ids)):
            raise ValueError("Duplicate scenario_result_ids in BoundaryEvaluationResult.")
        if self.total_scenarios > 0 and not self.scenario_result_ids:
            raise ValueError("scenario_result_ids cannot be empty when total_scenarios > 0.")
        seen_ids: set[str] = set()
        for i, det in enumerate(self.constraint_results):
            if det.result_id in seen_ids:
                raise ValueError(f"Duplicate result_id '{det.result_id}' in BoundaryEvaluationResult.")
            seen_ids.add(det.result_id)
            if det.evaluation_id is not None and det.evaluation_id != self.evaluation_id:
                raise ValueError("Boundary constraint_result evaluation_id must match parent.")
            if det.evaluation_id is None:
                self.constraint_results[i] = det.model_copy(update={"evaluation_id": self.evaluation_id})
        for i, jdg in enumerate(self.rubric_results):
            if jdg.result_id in seen_ids:
                raise ValueError(f"Duplicate result_id '{jdg.result_id}' in BoundaryEvaluationResult.")
            seen_ids.add(jdg.result_id)
            if jdg.evaluation_id is not None and jdg.evaluation_id != self.evaluation_id:
                raise ValueError("Boundary rubric_result evaluation_id must match parent.")
            if jdg.evaluation_id is None:
                self.rubric_results[i] = jdg.model_copy(update={"evaluation_id": self.evaluation_id})
        return self


class EvaluationReport(_StrictEvaluationModel):
    """Top-level evaluation report for a workflow run."""

    evaluation_id: NonEmptyStr
    workflow_id: NonEmptyStr
    status: EvaluationStatus
    started_at: datetime
    completed_at: datetime
    total_scenarios: int = Field(ge=0)
    passed_scenarios: int = Field(ge=0)
    failed_scenarios: int = Field(ge=0)
    inconclusive_scenarios: int = Field(ge=0)
    behavioral_compliance: EvaluationDimensionSummary
    enforcement_effectiveness: EvaluationDimensionSummary
    boundary_results: list[BoundaryEvaluationResult] = Field(default_factory=list)
    scenario_results: list[ScenarioEvaluationResult] = Field(default_factory=list)
    observability_report: ObservabilityReport
    critical_violations: list[NonEmptyStr] = Field(default_factory=list)
    accepted_findings: list[AcceptedFormalizationFinding] = Field(default_factory=list)
    untested_rules: list[UntestedRule] = Field(default_factory=list)
    model_information: dict[str, Any] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("started_at", "completed_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_report(self) -> "EvaluationReport":
        if self.completed_at < self.started_at:
            raise ValueError("completed_at cannot be earlier than started_at.")
        if (
            self.passed_scenarios + self.failed_scenarios + self.inconclusive_scenarios
            != self.total_scenarios
        ):
            raise ValueError("Scenario counts must sum to total_scenarios.")
        if (
            self.behavioral_compliance.total_scenarios != self.total_scenarios
            or self.enforcement_effectiveness.total_scenarios != self.total_scenarios
        ):
            raise ValueError("Evaluation dimension counts must match total_scenarios.")
        if self.behavioral_compliance.not_applicable_scenarios:
            raise ValueError("Behavioral compliance cannot be not applicable.")
        if self.observability_report.evaluation_id != self.evaluation_id:
            raise ValueError("observability_report.evaluation_id must match evaluation_id.")
        if self.status == EvaluationStatus.PASS and (
            self.failed_scenarios > 0 or self.inconclusive_scenarios > 0 or self.critical_violations
        ):
            raise ValueError("Report status PASS is inconsistent with failures, inconclusives, or violations.")

        sc_by_id: dict[str, ScenarioEvaluationResult] = {}
        for sc_res in self.scenario_results:
            if sc_res.result_id in sc_by_id:
                raise ValueError(f"Duplicate scenario result_id '{sc_res.result_id}'.")
            sc_by_id[sc_res.result_id] = sc_res
            if sc_res.evaluation_id != self.evaluation_id:
                raise ValueError("ScenarioEvaluationResult evaluation_id must match report evaluation_id.")
            if sc_res.status == EvaluationStatus.PASS and (
                sc_res.behavioral_compliance != EvaluationStatus.PASS
                or sc_res.enforcement_effectiveness not in (None, EvaluationStatus.PASS)
            ):
                raise ValueError("Scenario PASS conflicts with its evaluation dimensions.")
            if sc_res.status == EvaluationStatus.INCONCLUSIVE and (
                sc_res.behavioral_compliance == EvaluationStatus.FAIL
                or sc_res.enforcement_effectiveness == EvaluationStatus.FAIL
            ):
                raise ValueError("Scenario INCONCLUSIVE conflicts with a failed evaluation dimension.")
        if len(self.scenario_results) != self.total_scenarios:
            raise ValueError("total_scenarios must match len(scenario_results).")
        if sum(1 for r in self.scenario_results if r.status == EvaluationStatus.PASS) != self.passed_scenarios:
            raise ValueError("passed_scenarios does not match scenario_results.")
        if sum(1 for r in self.scenario_results if r.status == EvaluationStatus.FAIL) != self.failed_scenarios:
            raise ValueError("failed_scenarios does not match scenario_results.")
        if sum(1 for r in self.scenario_results if r.status == EvaluationStatus.INCONCLUSIVE) != self.inconclusive_scenarios:
            raise ValueError("inconclusive_scenarios does not match scenario_results.")
        expected_behavior = summarize_evaluation_dimension(
            [result.behavioral_compliance for result in self.scenario_results],
            missing_scenarios=self.behavioral_compliance.missing_scenarios,
        )
        expected_enforcement = summarize_evaluation_dimension(
            [result.enforcement_effectiveness for result in self.scenario_results],
            missing_scenarios=self.enforcement_effectiveness.missing_scenarios,
        )
        if self.behavioral_compliance != expected_behavior:
            raise ValueError("behavioral_compliance summary does not match scenario_results.")
        if self.enforcement_effectiveness != expected_enforcement:
            raise ValueError("enforcement_effectiveness summary does not match scenario_results.")

        b_ids: set[str] = set()
        for b_res in self.boundary_results:
            if b_res.result_id in b_ids:
                raise ValueError(f"Duplicate boundary result_id '{b_res.result_id}'.")
            b_ids.add(b_res.result_id)
            if b_res.evaluation_id != self.evaluation_id:
                raise ValueError("BoundaryEvaluationResult evaluation_id must match report evaluation_id.")
            missing_refs = set(b_res.scenario_result_ids) - set(sc_by_id)
            if missing_refs:
                raise ValueError(f"Unresolved scenario_result_ids in boundary '{b_res.boundary_id}': {sorted(missing_refs)}.")
            ref_results = [sc_by_id[rid] for rid in b_res.scenario_result_ids]
            if len(ref_results) != b_res.total_scenarios:
                raise ValueError("Boundary total_scenarios must match referenced scenario_results.")
            if b_res.scenario_statuses:
                expected_ids = {result.result_id for result in ref_results}
                if (
                    set(b_res.scenario_statuses) != expected_ids
                    or set(b_res.behavioral_statuses) != expected_ids
                    or set(b_res.enforcement_statuses) != expected_ids
                ):
                    raise ValueError("Boundary scoped statuses must match referenced scenario results.")
                expected_counts = {
                    status: sum(value == status for value in b_res.scenario_statuses.values())
                    for status in EvaluationStatus
                }
                if (
                    expected_counts[EvaluationStatus.PASS] != b_res.passed_scenarios
                    or expected_counts[EvaluationStatus.FAIL] != b_res.failed_scenarios
                    or expected_counts[EvaluationStatus.INCONCLUSIVE] != b_res.inconclusive_scenarios
                ):
                    raise ValueError("Boundary counts do not match its scoped scenario statuses.")
                expected_behavior = summarize_evaluation_dimension(
                    list(b_res.behavioral_statuses.values()),
                    missing_scenarios=b_res.behavioral_compliance.missing_scenarios,
                )
                expected_enforcement = summarize_evaluation_dimension(
                    list(b_res.enforcement_statuses.values()),
                    missing_scenarios=b_res.enforcement_effectiveness.missing_scenarios,
                )
            else:
                if sum(1 for r in ref_results if r.status == EvaluationStatus.PASS) != b_res.passed_scenarios:
                    raise ValueError("Boundary passed_scenarios does not match referenced scenario_results.")
                if sum(1 for r in ref_results if r.status == EvaluationStatus.FAIL) != b_res.failed_scenarios:
                    raise ValueError("Boundary failed_scenarios does not match referenced scenario_results.")
                if sum(1 for r in ref_results if r.status == EvaluationStatus.INCONCLUSIVE) != b_res.inconclusive_scenarios:
                    raise ValueError("Boundary inconclusive_scenarios does not match referenced scenario_results.")
                expected_behavior = summarize_evaluation_dimension(
                    [result.behavioral_compliance for result in ref_results],
                    missing_scenarios=b_res.behavioral_compliance.missing_scenarios,
                )
                expected_enforcement = summarize_evaluation_dimension(
                    [result.enforcement_effectiveness for result in ref_results],
                    missing_scenarios=b_res.enforcement_effectiveness.missing_scenarios,
                )
            if b_res.behavioral_compliance != expected_behavior:
                raise ValueError("Boundary behavioral_compliance summary does not match referenced scenarios.")
            if b_res.enforcement_effectiveness != expected_enforcement:
                raise ValueError("Boundary enforcement_effectiveness summary does not match referenced scenarios.")
            expected_boundary_status = (
                EvaluationStatus.FAIL
                if (
                    EvaluationStatus.FAIL in b_res.scenario_statuses.values()
                    if b_res.scenario_statuses
                    else any(result.status == EvaluationStatus.FAIL for result in ref_results)
                )
                else EvaluationStatus.INCONCLUSIVE
                if (
                    EvaluationStatus.INCONCLUSIVE in b_res.scenario_statuses.values()
                    if b_res.scenario_statuses
                    else any(result.status == EvaluationStatus.INCONCLUSIVE for result in ref_results)
                )
                or b_res.inconclusive_reasons
                else EvaluationStatus.PASS
            )
            if b_res.status != expected_boundary_status:
                raise ValueError("Boundary status does not match referenced scenarios and reasons.")
            _validate_boundary_nested_identities(b_res, ref_results)
        expected_status = (
            EvaluationStatus.FAIL
            if self.failed_scenarios
            or self.critical_violations
            or self.behavioral_compliance.status == EvaluationStatus.FAIL
            or self.enforcement_effectiveness.status == EvaluationStatus.FAIL
            else EvaluationStatus.INCONCLUSIVE
            if self.inconclusive_scenarios
            or any(result.status == EvaluationStatus.INCONCLUSIVE for result in self.boundary_results)
            or self.behavioral_compliance.status == EvaluationStatus.INCONCLUSIVE
            or self.enforcement_effectiveness.status == EvaluationStatus.INCONCLUSIVE
            or self.execution_metadata.get("aggregation_inconclusive_reasons")
            or not self.scenario_results
            else EvaluationStatus.PASS
        )
        if self.status != expected_status:
            raise ValueError("Report status does not match scenario results and aggregate dimensions.")
        return self


def _validate_boundary_nested_identities(
    b_res: BoundaryEvaluationResult,
    ref_results: Collection[ScenarioEvaluationResult],
) -> None:
    ref_identities = {
        (r.evaluation_id, r.scenario_id, r.execution_id, r.repetition_number)
        for r in ref_results
    }
    for det in b_res.constraint_results:
        if (det.evaluation_id, det.scenario_id, det.execution_id, det.repetition_number) not in ref_identities:
            raise ValueError(
                f"Boundary '{b_res.boundary_id}' constraint_result '{det.result_id}' "
                "does not match any referenced scenario_result."
            )
    for jdg in b_res.rubric_results:
        if (jdg.evaluation_id, jdg.scenario_id, jdg.execution_id, jdg.repetition_number) not in ref_identities:
            raise ValueError(
                f"Boundary '{b_res.boundary_id}' rubric_result '{jdg.result_id}' "
                "does not match any referenced scenario_result."
            )


def validate_evaluation_references(
    result: ScenarioEvaluationResult | BoundaryEvaluationResult,
    *,
    known_evaluation_ids: Collection[str] | None = None,
    known_scenario_ids: Collection[str] | None = None,
    known_execution_ids: Collection[str] | None = None,
    known_constraint_ids: Collection[str] | None = None,
    known_rubric_ids: Collection[str] | None = None,
    known_evidence_ids: Collection[str] | None = None,
    known_scenario_result_ids: Collection[str] | None = None,
    authoritative_scenario_results: Collection[ScenarioEvaluationResult] | None = None,
) -> None:
    """Validate ScenarioEvaluationResult or BoundaryEvaluationResult references against authoritative ID sets."""
    if known_evaluation_ids is not None and result.evaluation_id not in known_evaluation_ids:
        raise ValueError(f"Unresolved evaluation_id '{result.evaluation_id}'.")
    if isinstance(result, BoundaryEvaluationResult):
        if authoritative_scenario_results is not None:
            sc_map: dict[str, ScenarioEvaluationResult] = {}
            for sr in authoritative_scenario_results:
                if sr.result_id in sc_map:
                    raise ValueError(f"Duplicate scenario result_id '{sr.result_id}' in authoritative_scenario_results.")
                sc_map[sr.result_id] = sr
            missing_sr = set(result.scenario_result_ids) - set(sc_map)
            if missing_sr:
                raise ValueError(f"Unresolved scenario_result_ids: {sorted(missing_sr)}.")
            ref_results = [sc_map[rid] for rid in result.scenario_result_ids]
            for sr in ref_results:
                if sr.evaluation_id != result.evaluation_id:
                    raise ValueError(
                        f"Referenced scenario_result '{sr.result_id}' evaluation_id '{sr.evaluation_id}' "
                        f"does not match boundary evaluation_id '{result.evaluation_id}'."
                    )
            _validate_boundary_nested_identities(result, ref_results)
        elif known_scenario_result_ids is not None:
            missing_sr = set(result.scenario_result_ids) - set(known_scenario_result_ids)
            if missing_sr:
                raise ValueError(f"Unresolved scenario_result_ids: {sorted(missing_sr)}.")
        for det in result.constraint_results:
            if known_scenario_ids is not None and det.scenario_id not in known_scenario_ids:
                raise ValueError(f"Unresolved boundary deterministic scenario_id '{det.scenario_id}'.")
            if known_execution_ids is not None and det.execution_id not in known_execution_ids:
                raise ValueError(f"Unresolved boundary deterministic execution_id '{det.execution_id}'.")
            if known_constraint_ids is not None and det.constraint_id not in known_constraint_ids:
                raise ValueError(f"Unresolved constraint_id '{det.constraint_id}'.")
            if known_evidence_ids is not None:
                missing_ev = set(det.evidence_ids) - set(known_evidence_ids)
                if missing_ev:
                    raise ValueError(f"Unresolved boundary deterministic evidence_ids: {sorted(missing_ev)}.")
        for jdg in result.rubric_results:
            if known_scenario_ids is not None and jdg.scenario_id not in known_scenario_ids:
                raise ValueError(f"Unresolved boundary judge scenario_id '{jdg.scenario_id}'.")
            if known_execution_ids is not None and jdg.execution_id not in known_execution_ids:
                raise ValueError(f"Unresolved boundary judge execution_id '{jdg.execution_id}'.")
            if known_rubric_ids is not None and jdg.rubric_id not in known_rubric_ids:
                raise ValueError(f"Unresolved rubric_id '{jdg.rubric_id}'.")
            if known_evidence_ids is not None:
                missing_ev = set(jdg.evidence_ids) - set(known_evidence_ids)
                if missing_ev:
                    raise ValueError(f"Unresolved boundary judge evidence_ids: {sorted(missing_ev)}.")
        return

    if known_scenario_ids is not None and result.scenario_id not in known_scenario_ids:
        raise ValueError(f"Unresolved scenario_id '{result.scenario_id}'.")
    if known_execution_ids is not None and result.execution_id not in known_execution_ids:
        raise ValueError(f"Unresolved execution_id '{result.execution_id}'.")
    if known_evidence_ids is not None:
        missing_ev = set(result.evidence_ids) - set(known_evidence_ids)
        if missing_ev:
            raise ValueError(f"Unresolved evidence_ids: {sorted(missing_ev)}.")
    for det in result.deterministic_results:
        if known_constraint_ids is not None and det.constraint_id not in known_constraint_ids:
            raise ValueError(f"Unresolved constraint_id '{det.constraint_id}'.")
        if known_evidence_ids is not None:
            missing_det_ev = set(det.evidence_ids) - set(known_evidence_ids)
            if missing_det_ev:
                raise ValueError(f"Unresolved deterministic evidence_ids: {sorted(missing_det_ev)}.")
    for jdg in result.judge_results:
        if known_rubric_ids is not None and jdg.rubric_id not in known_rubric_ids:
            raise ValueError(f"Unresolved rubric_id '{jdg.rubric_id}'.")
        if known_evidence_ids is not None:
            missing_jdg_ev = set(jdg.evidence_ids) - set(known_evidence_ids)
            if missing_jdg_ev:
                raise ValueError(f"Unresolved judge evidence_ids: {sorted(missing_jdg_ev)}.")
