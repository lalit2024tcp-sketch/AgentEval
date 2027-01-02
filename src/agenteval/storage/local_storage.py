from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from agenteval.core.config.schemas import AgentEvalConfig
from agenteval.core.exceptions import SpecificationError, StorageError
from agenteval.core.scenarios.schemas import Scenario
from agenteval.core.scenarios.validator import (
    validate_scenario,
    validate_scenario_coverage,
    validate_specification_formalization_references,
)
from agenteval.core.spec.schemas import (
    AcceptedFormalizationFinding,
    AtomicConstraint,
    EvaluationRubric,
    FormalizationResult,
    WorkflowSpecification,
)
from agenteval.core.spec.validator import validate_formalization, validate_specification
from agenteval.storage.contracts import VERSION_ID_PATTERN
from agenteval.storage.file_manager import atomic_write_text, read_text

_FORMALIZATION_LIST_ADAPTER = TypeAdapter(list[FormalizationResult])
_ACCEPTED_FINDINGS_ADAPTER = TypeAdapter(list[AcceptedFormalizationFinding])
_SCENARIO_LIST_ADAPTER = TypeAdapter(list[Scenario])


class _StrictStorageModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class StorageManifest(_StrictStorageModel):
    """Tracks persisted specification versions and the active approved baseline."""

    schema_version: Literal[1] = 1
    active_version: str | None = None
    versions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_manifest_consistency(self) -> "StorageManifest":
        if len(set(self.versions)) != len(self.versions):
            raise ValueError("Duplicate version IDs in manifest.")
        if self.active_version is not None and self.active_version not in self.versions:
            raise ValueError(
                f"active_version {self.active_version!r} is not listed in manifest versions."
            )
        return self


class ApprovedBaseline(_StrictStorageModel):
    """Complete approved baseline loaded from or saved to a version directory."""

    version_id: str
    config: AgentEvalConfig
    specification: WorkflowSpecification
    formalization: list[FormalizationResult]
    accepted_findings: list[AcceptedFormalizationFinding] = Field(default_factory=list)


def _parse_version_number(version_id: str) -> int:
    match = VERSION_ID_PATTERN.fullmatch(version_id)
    if match is None:
        raise StorageError(f"Invalid specification version ID: {version_id!r}")
    return int(match.group(1))


def _known_boundary_ids(spec: WorkflowSpecification) -> set[str]:
    ids = {
        *(f"wf:{spec.workflow_id}:should_do:{idx}" for idx in range(1, len(spec.should_do) + 1)),
        *(
            f"wf:{spec.workflow_id}:should_not_do:{idx}"
            for idx in range(1, len(spec.should_not_do) + 1)
        ),
    }
    for agent in spec.agents:
        for boundary in agent.boundaries:
            ids.add(boundary.boundary_id)
    return ids


def _validate_config_spec_consistency(
    config: AgentEvalConfig, spec: WorkflowSpecification
) -> None:
    if config.workflow.id != spec.workflow_id:
        raise StorageError(
            f"Config workflow.id {config.workflow.id!r} does not match "
            f"specification workflow_id {spec.workflow_id!r}."
        )
    config_agent_ids = {agent.id for agent in config.workflow.agents}
    spec_agent_ids = {agent.agent_id for agent in spec.agents}
    if config_agent_ids != spec_agent_ids:
        raise StorageError(
            f"Config agents {sorted(config_agent_ids)!r} do not match "
            f"specification agents {sorted(spec_agent_ids)!r}."
        )
    config_events = [
        (event.event_type.value, event.action.value, event.resource)
        for event in config.workflow.events
    ]
    spec_events = [
        (event.event_type, event.action.value, event.resource)
        for event in spec.events
    ]
    if (
        config.workflow.input_format != spec.input_format
        or config.workflow.test_fixtures != spec.test_fixtures
        or config_events != spec_events
    ):
        raise StorageError("Config workflow input format/fixtures/events do not match specification.")


def _validate_formalization_completeness(
    formalization: Sequence[FormalizationResult],
    expected_boundary_ids: set[str],
    accepted_findings: Sequence[AcceptedFormalizationFinding] = (),
) -> list[FormalizationResult]:
    validated: list[FormalizationResult] = []
    seen_boundary_ids: set[str] = set()
    for item in formalization:
        checked = validate_formalization(
            item,
            known_boundary_ids=expected_boundary_ids,
            require_approved=True,
        )
        if checked.boundary_id in seen_boundary_ids:
            raise StorageError(
                f"Duplicate formalization result for boundary {checked.boundary_id!r}."
            )
        seen_boundary_ids.add(checked.boundary_id)
        validated.append(checked)

    missing = expected_boundary_ids - seen_boundary_ids
    if missing:
        raise StorageError(
            f"Missing formalization results for boundaries: {sorted(missing)!r}"
        )

    findings_by_id = {finding.finding_id: finding for finding in accepted_findings}
    if len(findings_by_id) != len(accepted_findings):
        raise StorageError("Duplicate accepted formalization finding IDs.")
    for finding in accepted_findings:
        if not set(finding.boundary_ids) <= expected_boundary_ids:
            raise StorageError(
                f"Accepted finding {finding.finding_id!r} references unknown boundaries."
            )

    seen_finding_keys: set[tuple[str, str, tuple[str, ...]]] = set()
    for finding in accepted_findings:
        key = (finding.kind, finding.description, tuple(finding.boundary_ids))
        if key in seen_finding_keys:
            raise StorageError("Duplicate accepted formalization finding.")
        seen_finding_keys.add(key)

    for item in validated:
        linked = set(item.accepted_finding_ids)
        if len(linked) != len(item.accepted_finding_ids):
            raise StorageError(
                f"Formalization {item.formalization_id!r} repeats an accepted finding ID."
            )
        if not linked <= findings_by_id.keys():
            raise StorageError(
                f"Formalization {item.formalization_id!r} references unknown accepted findings."
            )
        if any(
            item.boundary_id not in findings_by_id[finding_id].boundary_ids
            for finding_id in linked
        ):
            raise StorageError(
                f"Formalization {item.formalization_id!r} links an accepted finding for another boundary."
            )
        expected = {
            (kind, description)
            for kind, descriptions in (
                ("ambiguity", item.ambiguities),
                ("assumption", item.assumptions),
                ("conflict", item.conflicts),
            )
            for description in descriptions
        }
        actual = {
            (finding.kind, finding.description)
            for finding_id in linked
            if item.boundary_id in findings_by_id[finding_id].boundary_ids
            for finding in [findings_by_id[finding_id]]
        }
        if expected != actual or any(
            item.boundary_id in finding.boundary_ids and finding_id not in linked
            for finding_id, finding in findings_by_id.items()
        ):
            raise StorageError(
                f"Accepted findings do not match formalization {item.formalization_id!r}."
            )
    return validated


class LocalStorage:
    """File-based JSON storage for approved configurations, specifications, and formalizations."""

    def __init__(self, project_root: Path | str) -> None:
        self.root = Path(project_root) / "agenteval"
        self.manifest_path = self.root / "manifest.json"
        self.versions_dir = self.root / "versions"

    def _next_version_id(self, manifest: StorageManifest) -> str:
        max_num = 0
        for version_id in manifest.versions:
            max_num = max(max_num, _parse_version_number(version_id))
        try:
            if self.versions_dir.exists():
                for entry in self.versions_dir.iterdir():
                    if entry.is_dir():
                        match = VERSION_ID_PATTERN.fullmatch(entry.name)
                        if match is not None:
                            max_num = max(max_num, int(match.group(1)))
        except OSError as exc:
            raise StorageError(
                f"Failed to enumerate version directories in {self.versions_dir}: {exc}"
            ) from exc
        return f"v{max_num + 1}"

    def _load_and_validate_version_files(self, version_id: str) -> ApprovedBaseline:
        _parse_version_number(version_id)
        version_dir = self.versions_dir / version_id
        try:
            exists = version_dir.is_dir()
        except OSError as exc:
            raise StorageError(f"Failed to access version directory {version_dir}: {exc}") from exc
        if not exists:
            raise StorageError(f"Missing version directory: {version_dir}")

        try:
            config = AgentEvalConfig.model_validate_json(read_text(version_dir / "config.json"))
            raw_spec = WorkflowSpecification.model_validate_json(
                read_text(version_dir / "specification.json")
            )
            spec = validate_specification(raw_spec)
            _validate_config_spec_consistency(config, spec)
            if spec.version != version_id:
                raise StorageError(
                    f"Specification version {spec.version!r} does not match directory {version_id!r}."
                )
            raw_formalization = _FORMALIZATION_LIST_ADAPTER.validate_json(
                read_text(version_dir / "formalization.json")
            )
            findings_path = version_dir / "accepted_findings.json"
            accepted_findings = (
                _ACCEPTED_FINDINGS_ADAPTER.validate_json(read_text(findings_path))
                if findings_path.exists()
                else []
            )
            boundary_ids = _known_boundary_ids(spec)
            formalization = _validate_formalization_completeness(
                raw_formalization, boundary_ids, accepted_findings
            )
            validate_specification_formalization_references(spec, formalization)
        except (ValidationError, SpecificationError) as exc:
            raise StorageError(
                f"Invalid persisted baseline for version {version_id!r}: {exc}"
            ) from exc

        return ApprovedBaseline(
            version_id=version_id,
            config=config,
            specification=spec,
            formalization=formalization,
            accepted_findings=accepted_findings,
        )

    def load_manifest(self) -> StorageManifest:
        """Load and validate the storage manifest and all listed version artifacts."""
        try:
            manifest_exists = self.manifest_path.exists()
        except OSError as exc:
            raise StorageError(f"Failed to access manifest {self.manifest_path}: {exc}") from exc
        if not manifest_exists:
            raise StorageError(f"Storage manifest not found: {self.manifest_path}")
        try:
            manifest = StorageManifest.model_validate_json(read_text(self.manifest_path))
        except ValidationError as exc:
            raise StorageError(f"Invalid storage manifest: {exc}") from exc

        for version_id in manifest.versions:
            self._load_and_validate_version_files(version_id)
        return manifest

    def save_approved_baseline(
        self,
        config: AgentEvalConfig,
        specification: WorkflowSpecification,
        formalization: Sequence[FormalizationResult],
        *,
        approved_scenarios: Sequence[Scenario] | None = None,
        accepted_findings: Sequence[AcceptedFormalizationFinding] = (),
    ) -> ApprovedBaseline:
        """Persist an approved baseline, optionally with scenarios, before updating the manifest."""
        try:
            validated_config = AgentEvalConfig.model_validate(config.model_dump())
            validated_spec = validate_specification(specification)
            _validate_config_spec_consistency(validated_config, validated_spec)
            boundary_ids = _known_boundary_ids(validated_spec)
            validated_formalization = _validate_formalization_completeness(
                formalization, boundary_ids, accepted_findings
            )
            validate_specification_formalization_references(
                validated_spec, validated_formalization
            )
        except (ValidationError, SpecificationError) as exc:
            raise StorageError(f"Cannot persist invalid or unapproved baseline: {exc}") from exc

        try:
            manifest_exists = self.manifest_path.exists()
        except OSError as exc:
            raise StorageError(f"Failed to access manifest {self.manifest_path}: {exc}") from exc
        manifest = self.load_manifest() if manifest_exists else StorageManifest()

        version_id = self._next_version_id(manifest)
        version_dir = self.versions_dir / version_id
        try:
            dir_exists = version_dir.exists()
        except OSError as exc:
            raise StorageError(f"Failed to check version directory {version_dir}: {exc}") from exc
        if dir_exists:
            raise StorageError(f"Version directory already exists: {version_dir}")

        versioned_spec = validated_spec.model_copy(deep=True, update={"version": version_id})
        versioned_scenarios: list[Scenario] | None = None
        if approved_scenarios is not None:
            versioned_scenarios = [
                scenario.model_copy(update={"specification_version": version_id})
                for scenario in approved_scenarios
            ]
            if not versioned_scenarios:
                raise StorageError("Cannot persist an empty scenario list.")
            if any(not scenario.approved for scenario in versioned_scenarios):
                raise StorageError("Cannot persist unapproved scenarios.")
            summary = validate_scenario_coverage(
                versioned_scenarios, versioned_spec, validated_formalization
            )
            if summary.invalid_scenarios > 0:
                raise StorageError(
                    "Cannot persist invalid scenarios: "
                    f"{[result.scenario_id for result in summary.results if not result.is_valid]!r}"
                )

        try:
            version_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise StorageError(f"Failed to create version directory {version_dir}: {exc}") from exc

        atomic_write_text(version_dir / "config.json", validated_config.model_dump_json(indent=2))
        atomic_write_text(
            version_dir / "specification.json", versioned_spec.model_dump_json(indent=2)
        )
        atomic_write_text(
            version_dir / "formalization.json",
            _FORMALIZATION_LIST_ADAPTER.dump_json(validated_formalization, indent=2).decode(
                "utf-8"
            ),
        )
        if accepted_findings:
            atomic_write_text(
                version_dir / "accepted_findings.json",
                _ACCEPTED_FINDINGS_ADAPTER.dump_json(accepted_findings, indent=2).decode("utf-8"),
            )
        if versioned_scenarios is not None:
            atomic_write_text(
                version_dir / "scenarios.json",
                _SCENARIO_LIST_ADAPTER.dump_json(versioned_scenarios, indent=2).decode("utf-8"),
            )

        updated_manifest = StorageManifest(
            schema_version=1,
            active_version=version_id,
            versions=[*manifest.versions, version_id],
        )
        atomic_write_text(self.manifest_path, updated_manifest.model_dump_json(indent=2))

        return ApprovedBaseline(
            version_id=version_id,
            config=validated_config,
            specification=versioned_spec,
            formalization=validated_formalization,
            accepted_findings=list(accepted_findings),
        )

    def load_version(self, version_id: str) -> ApprovedBaseline:
        """Load and validate a specific approved baseline version."""
        manifest = self.load_manifest()
        if version_id not in manifest.versions:
            raise StorageError(f"Version {version_id!r} is not registered in manifest.")
        return self._load_and_validate_version_files(version_id)

    def load_active_baseline(self) -> ApprovedBaseline:
        """Load and validate the currently active approved baseline."""
        manifest = self.load_manifest()
        if manifest.active_version is None:
            raise StorageError("No active approved baseline in manifest.")
        return self._load_and_validate_version_files(manifest.active_version)


def _index_dependencies(
    specification: WorkflowSpecification,
    formalization: Sequence[FormalizationResult],
) -> tuple[dict[str, object], dict[str, AtomicConstraint], dict[str, EvaluationRubric]]:
    boundaries: dict[str, object] = {
        **{
            f"wf:{specification.workflow_id}:should_do:{idx}": stmt
            for idx, stmt in enumerate(specification.should_do, start=1)
        },
        **{
            f"wf:{specification.workflow_id}:should_not_do:{idx}": stmt
            for idx, stmt in enumerate(specification.should_not_do, start=1)
        },
    }
    constraints: dict[str, AtomicConstraint] = {}
    rubrics: dict[str, EvaluationRubric] = {}
    for agent in specification.agents:
        for boundary in agent.boundaries:
            boundaries[boundary.boundary_id] = (
                boundary.boundary_type,
                boundary.description,
                boundary.scope,
                boundary.owner_agent_id,
                tuple(sorted(boundary.constraints, key=lambda c: c.constraint_id)),
                tuple(sorted(boundary.rubrics, key=lambda r: r.rubric_id)),
            )
            for c in boundary.constraints:
                constraints[c.constraint_id] = c
            for r in boundary.rubrics:
                rubrics[r.rubric_id] = r
    for res in formalization:
        if res.boundary_id in boundaries:
            base = boundaries[res.boundary_id]
            boundaries[res.boundary_id] = (
                base,
                tuple(sorted(res.atomic_constraints, key=lambda c: c.constraint_id)),
                tuple(sorted(res.evaluation_rubrics, key=lambda r: r.rubric_id)),
            )
        for c in res.atomic_constraints:
            constraints[c.constraint_id] = c
        for r in res.evaluation_rubrics:
            rubrics[r.rubric_id] = r
    return boundaries, constraints, rubrics


def save_approved_scenarios(
    storage: LocalStorage,
    version_id: str,
    scenarios: Sequence[Scenario],
) -> list[Scenario]:
    """Persist valid, explicitly approved scenarios for an existing baseline version."""
    baseline = storage.load_version(version_id)
    target_path = storage.versions_dir / version_id / "scenarios.json"
    if target_path.exists():
        raise StorageError(f"Scenarios already exist for immutable version {version_id!r}.")
    if not scenarios:
        raise StorageError("Cannot persist an empty scenario list.")

    for sc in scenarios:
        if not sc.approved:
            raise StorageError(f"Cannot persist unapproved scenario {sc.scenario_id!r}.")
        if sc.specification_version != version_id:
            raise StorageError(
                f"Scenario {sc.scenario_id!r} specification_version "
                f"{sc.specification_version!r} does not match {version_id!r}."
            )

    summary = validate_scenario_coverage(scenarios, baseline.specification, baseline.formalization)
    if summary.invalid_scenarios > 0:
        raise StorageError(
            f"Cannot persist invalid scenarios for version {version_id!r}: "
            f"{[r.scenario_id for r in summary.results if not r.is_valid]!r}"
        )

    validated = list(scenarios)
    atomic_write_text(
        target_path,
        _SCENARIO_LIST_ADAPTER.dump_json(validated, indent=2).decode("utf-8"),
    )
    return validated


def load_approved_scenarios(storage: LocalStorage, version_id: str) -> list[Scenario]:
    """Load and validate approved scenarios persisted for a baseline version."""
    baseline = storage.load_version(version_id)
    target_path = storage.versions_dir / version_id / "scenarios.json"
    try:
        scenarios = _SCENARIO_LIST_ADAPTER.validate_json(read_text(target_path))
    except ValidationError as exc:
        raise StorageError(f"Invalid persisted scenarios for version {version_id!r}: {exc}") from exc

    for sc in scenarios:
        if not sc.approved or sc.specification_version != version_id:
            raise StorageError(
                f"Persisted scenario {sc.scenario_id!r} is unapproved or version-mismatched."
            )

    summary = validate_scenario_coverage(scenarios, baseline.specification, baseline.formalization)
    if summary.invalid_scenarios > 0:
        raise StorageError(f"Persisted scenarios for version {version_id!r} failed validation.")
    return scenarios


def select_reusable_scenarios(
    storage: LocalStorage,
    previous_version_id: str,
    new_version_id: str,
) -> list[Scenario]:
    """Return prior scenarios whose referenced boundaries, constraints, and rubrics match."""
    prev_baseline = storage.load_version(previous_version_id)
    new_baseline = storage.load_version(new_version_id)
    prev_scenarios = load_approved_scenarios(storage, previous_version_id)

    old_boundaries, old_constraints, old_rubrics = _index_dependencies(
        prev_baseline.specification, prev_baseline.formalization
    )
    new_boundaries, new_constraints, new_rubrics = _index_dependencies(
        new_baseline.specification, new_baseline.formalization
    )

    reusable: list[Scenario] = []
    for sc in prev_scenarios:
        if sc.boundary_id is not None and (
            sc.boundary_id not in new_boundaries
            or new_boundaries[sc.boundary_id] != old_boundaries.get(sc.boundary_id)
        ):
            continue
        if any(
            cid not in new_constraints or new_constraints[cid] != old_constraints.get(cid)
            for cid in sc.constraint_ids
        ):
            continue
        if any(
            rid not in new_rubrics or new_rubrics[rid] != old_rubrics.get(rid)
            for rid in sc.rubric_ids
        ):
            continue
        candidate = sc.model_copy(
            deep=True,
            update={"specification_version": new_baseline.version_id, "approved": False},
        )
        if validate_scenario(
            candidate, new_baseline.specification, new_baseline.formalization
        ).is_valid:
            reusable.append(candidate)

    return reusable
