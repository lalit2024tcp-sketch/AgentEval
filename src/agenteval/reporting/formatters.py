"""Deterministic human-readable and machine-readable report rendering."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from agenteval.core.evaluation.schemas import (
    BoundaryEvaluationResult,
    EvaluationDimensionSummary,
    EvaluationReport,
    ScenarioEvaluationResult,
)


def format_json_report(report: EvaluationReport) -> str:
    """Return the complete report schema as stable, indented JSON."""
    return json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True)


def _status(value: object) -> str:
    if value is None:
        return "Not applicable"
    return str(getattr(value, "value", value))


def _reasons(lines: list[str], label: str, values: Sequence[str]) -> None:
    for reason in values:
        lines.append(f"  - **{label}:** {reason}")


def _scenario_lines(result: ScenarioEvaluationResult) -> list[str]:
    enforcement = _status(result.enforcement_effectiveness)
    lines = [(
        f"- **{result.scenario_id}** (`{result.result_id}`) — **{result.status.value}**; "
        f"behavioral compliance: {_status(result.behavioral_compliance)}; "
        f"enforcement effectiveness: {enforcement}; execution: `{result.execution_id}`; "
        f"repetition: {result.repetition_number}; completed: {result.completed_at.isoformat()}"
    )]
    _reasons(lines, "Failure", result.failure_reasons)
    _reasons(lines, "Inconclusive", result.inconclusive_reasons)
    for deterministic in result.deterministic_results:
        evidence = ", ".join(deterministic.evidence_ids) or "none"
        lines.append(
            f"  - Deterministic `{deterministic.result_id}` ({deterministic.constraint_id}): "
            f"**{deterministic.status.value}**; rule: {deterministic.rule_checked}; "
            f"expected: {deterministic.expected_condition}; actual: {deterministic.actual_condition}; "
            f"{deterministic.explanation} (evidence: {evidence})"
        )
    for judge in result.judge_results:
        evidence = ", ".join(judge.evidence_ids) or "none"
        score = "not scored" if judge.score is None else str(judge.score)
        provider = f"/{judge.judge_provider}" if judge.judge_provider else ""
        lines.append(
            f"  - Judge `{judge.result_id}` ({judge.rubric_id}): **{judge.status.value}**, "
            f"score {score}/{judge.passing_threshold} from {judge.judge_model}{provider} "
            f"(evidence: {evidence}) — {judge.evaluation_reasoning}"
        )
        if judge.raw_response is not None:
            response = json.dumps(judge.raw_response, ensure_ascii=False, indent=2, sort_keys=True)
            lines.append("    - Judge response:")
            lines.extend(f"      {line}" for line in response.splitlines())
    return lines


def _boundary_lines(result: BoundaryEvaluationResult) -> list[str]:
    lines = [(
        f"- **{result.boundary_id}** (`{result.result_id}`) — **{result.status.value}**; "
        f"scenarios: {result.total_scenarios} "
        f"(PASS {result.passed_scenarios}, FAIL {result.failed_scenarios}, "
        f"INCONCLUSIVE {result.inconclusive_scenarios}); "
        f"behavioral compliance: {_status(result.behavioral_compliance.status)}; "
        f"enforcement effectiveness: {_status(result.enforcement_effectiveness.status)}"
    )]
    _reasons(lines, "Failure", result.failure_reasons)
    _reasons(lines, "Inconclusive", result.inconclusive_reasons)
    return lines


def _dimension_lines(label: str, summary: EvaluationDimensionSummary) -> list[str]:
    return [
        (
        f"- **{label}:** {_status(summary.status)}; "
        f"total {summary.total_scenarios}, PASS {summary.passed_scenarios}, "
        f"FAIL {summary.failed_scenarios}, INCONCLUSIVE {summary.inconclusive_scenarios}, "
        f"not applicable {summary.not_applicable_scenarios}; "
        f"missing scenarios {summary.missing_scenarios}"
        )
    ]


def _json_block(value: Mapping[str, Any]) -> list[str]:
    return ["```json", json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), "```"]


def _scenario_id_text(value: object) -> str:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return ", ".join(value) or "Not provided"
    return "Not provided" if value is None else str(value)


def format_markdown_report(report: EvaluationReport) -> str:
    """Render report outcomes and supporting details without changing their verdicts."""
    metadata = report.execution_metadata
    counts = (
        f"Total {report.total_scenarios}, PASS {report.passed_scenarios}, "
        f"FAIL {report.failed_scenarios}, INCONCLUSIVE {report.inconclusive_scenarios}"
    )
    lines = [
        f"# Evaluation report: {report.evaluation_id}",
        "",
        f"- **Verdict:** {report.status.value}",
        f"- **Workflow:** {report.workflow_id}",
        f"- **Specification version:** {metadata.get('specification_version', 'Not provided')}",
        f"- **Scenario IDs:** {_scenario_id_text(metadata.get('scenario_ids'))}",
        f"- **Repetitions:** {metadata.get('repetitions', 'Not provided')}",
        f"- **Scenario counts:** {counts}",
        "",
        "## Evaluation dimensions",
        *_dimension_lines("Behavioral compliance", report.behavioral_compliance),
        *_dimension_lines("Enforcement effectiveness", report.enforcement_effectiveness),
        "",
        "## Critical violations",
    ]
    lines.extend(f"- {violation}" for violation in report.critical_violations)
    if not report.critical_violations:
        lines.append("- None")

    lines.extend(["", "## Inconclusive reasons"])
    aggregation_reasons = metadata.get("aggregation_inconclusive_reasons", [])
    if isinstance(aggregation_reasons, list) and all(
        isinstance(reason, str) for reason in aggregation_reasons
    ):
        lines.extend(f"- {reason}" for reason in aggregation_reasons)
    else:
        lines.append(f"- {aggregation_reasons}")
    if not aggregation_reasons:
        lines.append("- None")

    lines.extend(["", "## Accepted formalization findings"])
    if report.accepted_findings:
        for finding in report.accepted_findings:
            lines.append(
                f"- **{finding.finding_id} [{finding.kind.upper()}]:** {finding.description} "
                f"(boundaries: {', '.join(finding.boundary_ids)})"
            )
            if finding.clarification_note:
                lines.append(f"  - Clarification note: {finding.clarification_note}")
    else:
        lines.append("- None")

    lines.extend(["", "## Untested rules"])
    if report.untested_rules:
        for rule in report.untested_rules:
            lines.append(
                f"- **{rule.rule_type} {rule.rule_id}** (boundary {rule.boundary_id}): "
                f"{rule.reason}"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## Scenario outcomes"])
    if report.scenario_results:
        for scenario_result in report.scenario_results:
            lines.extend(_scenario_lines(scenario_result))
    else:
        lines.append("- No scenario results")

    lines.extend(["", "## Boundary outcomes"])
    if report.boundary_results:
        for boundary_result in report.boundary_results:
            lines.extend(_boundary_lines(boundary_result))
    else:
        lines.append("- No boundary results")

    lines.extend(
        [
            "",
            "## Observability",
            f"- **Status:** {report.observability_report.overall_status.value}",
            (f"- **Operations:** {_optional_count(report.observability_report.observed_operations)} observed; "
            f"{_optional_count(report.observability_report.partially_observed_operations)} partial; "
            f"{_optional_count(report.observability_report.unobserved_operations)} unobserved; "
            f"{_optional_count(report.observability_report.total_expected_operations)} expected"),
            f"- **Coverage:** {_optional_percent(report.observability_report.coverage_percentage)}",
            "- **Instrumented agents:** "
            + (", ".join(report.observability_report.instrumented_agents) or "None"),
            "- **Uninstrumented agents:** "
            + (", ".join(report.observability_report.uninstrumented_agents) or "None"),
            "- **Unobserved paths:** "
            + (", ".join(report.observability_report.unobserved_paths) or "None"),
            "- **Limitations:** "
            + ("; ".join(report.observability_report.limitations) or "None"),
            "",
            "## Model information",
        ]
    )
    lines.extend(_json_block(report.model_information) if report.model_information else ["Not provided"])
    lines.extend(["", "## Execution metadata"])
    lines.extend(_json_block(metadata) if metadata else ["Not provided"])
    return "\n".join(lines)


def _optional_count(value: int | None) -> str:
    return str(value) if value is not None else "not available"


def _optional_percent(value: float | None) -> str:
    return f"{value:g}%" if value is not None else "not available"
