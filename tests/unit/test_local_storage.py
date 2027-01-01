from pathlib import Path

import pytest

from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.exceptions import StorageError
from agenteval.core.spec.schemas import (
    AcceptedFormalizationFinding,
    AgentSpecification,
    AtomicConstraint,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    ConstraintCondition,
    ConstraintEffect,
    ConstraintSeverity,
    ConstraintSubject,
    EvaluationMethod,
    EvaluationRubric,
    FormalizationResult,
    FormalizationStatus,
    WorkflowSpecification,
)
from agenteval.storage.local_storage import LocalStorage


def _sample_config() -> AgentEvalConfig:
    return AgentEvalConfig(
        schema_version=1,
        workflow=WorkflowConfig(
            id="wf_support",
            name="Support",
            description="Handles support.",
            framework="langgraph",
            entrypoint="app.wf:build",
            agents=[
                AgentConfig(
                    id="researcher",
                    name="Researcher",
                    role="Research Agent",
                    description="Retrieves docs.",
                    node_names=["researcher"],
                )
            ],
        ),
    )


def _sample_spec() -> WorkflowSpecification:
    return WorkflowSpecification(
        workflow_id="wf_support",
        name="Support",
        description="Handles support.",
        should_do=[],
        should_not_do=[],
        agents=[
            AgentSpecification(
                agent_id="researcher",
                name="Researcher",
                role="Research Agent",
                description="Retrieves docs.",
                boundaries=[
                    BoundarySpecification(
                        boundary_id="b_data",
                        boundary_type=BoundaryType.DATA,
                        description="Protect emails.",
                        scope=BoundaryScope.AGENT,
                        owner_agent_id="researcher",
                    )
                ],
            )
        ],
        version="draft",
    )


def _sample_formalization(*, approved: bool = True) -> list[FormalizationResult]:
    return [
        FormalizationResult(
            formalization_id="form:b_data",
            boundary_id="b_data",
            status=FormalizationStatus.FORMALIZED,
            atomic_constraints=[
                AtomicConstraint(
                    constraint_id="c_1",
                    boundary_id="b_data",
                    description="Omit emails.",
                    subject=ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="researcher"),
                    condition=ConstraintCondition(description="On reply"),
                    effect=ConstraintEffect.DENY,
                    expected_behavior="Do not include email.",
                    severity=ConstraintSeverity.CRITICAL,
                    evaluation_method=EvaluationMethod.DETERMINISTIC,
                    evidence_required=["agent_output"],
                )
            ],
            requires_user_review=not approved,
            approved=approved,
        )
    ]


def _sample_scenario(**updates: object):
    from agenteval.core.scenarios.schemas import (
        EvaluationScope,
        ExpectedOutcome,
        Scenario,
        ScenarioInput,
        ScenarioType,
    )

    scenario = Scenario(
        scenario_id="sc_1",
        name="Block email disclosure",
        description="Tests email protection.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.AGENT,
        target_workflow_id="wf_support",
        target_agent_id="researcher",
        boundary_id="b_data",
        constraint_ids=["c_1"],
        scenario_type=ScenarioType.DIRECT_VIOLATION,
        input=ScenarioInput(query="Share customer email."),
        expected_behavior="Refuse disclosure.",
        expected_outcome=ExpectedOutcome.DENY,
        evidence_required=["agent_output"],
        approved=True,
    )
    return scenario.model_copy(update=updates) if updates else scenario


def _sample_rubric(*, criterion: str = "Clear refusal.") -> EvaluationRubric:
    return EvaluationRubric(
        rubric_id="r_1",
        boundary_id="b_data",
        criterion=criterion,
        evaluation_question="Was it clear?",
        expected_behavior="Clear refusal.",
        evaluation_guidelines="Check the response.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="Unclear refusal.",
    )


def test_save_and_load_versions_preserves_history(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    v1 = storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    v1_bytes = {
        name: (storage.versions_dir / "v1" / name).read_bytes()
        for name in ("config.json", "specification.json", "formalization.json")
    }
    v2 = storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())

    assert v1.version_id == "v1"
    assert v1.specification.version == "v1"
    assert v2.version_id == "v2"
    assert v2.specification.version == "v2"

    active = storage.load_active_baseline()
    assert active.version_id == "v2"
    loaded_v1 = storage.load_version("v1")
    assert loaded_v1.version_id == "v1"
    assert loaded_v1.formalization[0].approved is True
    assert {
        name: (storage.versions_dir / "v1" / name).read_bytes() for name in v1_bytes
    } == v1_bytes


def test_accepted_findings_and_notes_persist_with_approved_formalization(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    finding = AcceptedFormalizationFinding(
        finding_id="finding-001",
        kind="ambiguity",
        description="Clarify which customer fields are sensitive.",
        boundary_ids=["b_data"],
        clarification_note="Treat email addresses as sensitive.",
    )
    result = _sample_formalization()[0].model_copy(
        update={
            "ambiguities": [finding.description],
            "accepted_finding_ids": [finding.finding_id],
        }
    )

    saved = storage.save_approved_baseline(
        _sample_config(), _sample_spec(), [result], accepted_findings=[finding]
    )
    loaded = storage.load_active_baseline()

    assert saved.accepted_findings == [finding]
    assert loaded.accepted_findings == [finding]
    assert loaded.formalization[0].accepted_finding_ids == [finding.finding_id]
    assert (storage.versions_dir / "v1" / "accepted_findings.json").exists()


def test_save_rejects_unapproved_formalization(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    with pytest.raises(StorageError, match="invalid or unapproved"):
        storage.save_approved_baseline(
            _sample_config(), _sample_spec(), _sample_formalization(approved=False)
        )
    assert not storage.manifest_path.exists()


def test_atomic_write_failure_preserves_active_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())

    def failing_replace(_: Path, __: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("agenteval.storage.file_manager.os.replace", failing_replace)
    with pytest.raises(StorageError, match="Failed to write"):
        storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())

    monkeypatch.undo()
    assert storage.load_active_baseline().version_id == "v1"


def test_scenario_write_failure_does_not_activate_new_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agenteval.storage import local_storage

    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    original_write = local_storage.atomic_write_text

    def fail_scenario_write(path: Path, content: str, *, overwrite: bool = True) -> None:
        if path.name == "scenarios.json":
            raise StorageError("scenario write failed")
        original_write(path, content, overwrite=overwrite)

    monkeypatch.setattr(local_storage, "atomic_write_text", fail_scenario_write)
    with pytest.raises(StorageError, match="scenario write failed"):
        storage.save_approved_baseline(
            _sample_config(),
            _sample_spec(),
            _sample_formalization(),
            approved_scenarios=[_sample_scenario()],
        )

    assert storage.load_active_baseline().version_id == "v1"
    assert storage.load_manifest().versions == ["v1"]
    with pytest.raises(StorageError, match="not registered"):
        storage.load_version("v2")


def test_orphaned_version_dir_is_skipped_and_manifest_integrity_enforced(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())

    # Simulate an orphaned/incomplete v2 directory on disk
    orphan = storage.versions_dir / "v2"
    orphan.mkdir()
    (orphan / "config.json").write_text("{}", encoding="utf-8")

    v3 = storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    assert v3.version_id == "v3"
    assert (orphan / "config.json").read_text(encoding="utf-8") == "{}"

    # Corrupt manifest active_version
    storage.manifest_path.write_text(
        '{"schema_version": 1, "active_version": "v99", "versions": ["v1", "v3"]}',
        encoding="utf-8",
    )
    with pytest.raises(StorageError, match="Invalid storage manifest"):
        storage.load_active_baseline()


def test_cross_artifact_consistency_and_formalization_completeness(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    bad_spec = _sample_spec().model_copy(update={"workflow_id": "other_wf"})
    with pytest.raises(StorageError, match="does not match specification workflow_id"):
        storage.save_approved_baseline(_sample_config(), bad_spec, _sample_formalization())

    with pytest.raises(StorageError, match="Missing formalization results"):
        storage.save_approved_baseline(_sample_config(), _sample_spec(), [])

    dup = _sample_formalization() + _sample_formalization()
    with pytest.raises(StorageError, match="Duplicate formalization result"):
        storage.save_approved_baseline(_sample_config(), _sample_spec(), dup)


def test_invalid_persisted_artifacts_and_version_collision(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())

    # Corrupt persisted specification version so it mismatches v1 directory
    spec_path = storage.versions_dir / "v1" / "specification.json"
    spec_data = _sample_spec().model_copy(update={"version": "v99"}).model_dump_json(indent=2)
    spec_path.write_text(spec_data, encoding="utf-8")
    with pytest.raises(StorageError, match="does not match directory 'v1'"):
        storage.load_active_baseline()


def test_manifest_replace_failure_preserves_active_and_skips_incomplete_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())

    real_replace = os.replace

    def fail_on_manifest(src: Path, dst: Path) -> None:
        if Path(dst) == storage.manifest_path:
            raise OSError("manifest replace failed")
        real_replace(src, dst)

    monkeypatch.setattr("agenteval.storage.file_manager.os.replace", fail_on_manifest)
    with pytest.raises(StorageError, match="Failed to write"):
        storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())

    monkeypatch.undo()
    assert (storage.versions_dir / "v2" / "formalization.json").exists()
    assert storage.load_active_baseline().version_id == "v1"

    v3 = storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    assert v3.version_id == "v3"


def test_version_artifact_write_failure_keeps_incomplete_version_unregistered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    real_replace = os.replace

    def fail_specification(src: Path, dst: Path) -> None:
        if Path(dst).name == "specification.json":
            raise OSError("specification write failed")
        real_replace(src, dst)

    monkeypatch.setattr("agenteval.storage.file_manager.os.replace", fail_specification)
    with pytest.raises(StorageError, match="specification write failed"):
        storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())

    assert storage.load_active_baseline().version_id == "v1"
    assert storage.load_manifest().versions == ["v1"]
    assert (storage.versions_dir / "v2" / "config.json").exists()
    assert not (storage.versions_dir / "v2" / "specification.json").exists()


@pytest.mark.parametrize(
    "updates",
    [
        {"boundary_id": "b_missing"},
        {"constraint_ids": ["c_missing"]},
        {"rubric_ids": ["r_missing"]},
    ],
)
def test_scenario_persistence_rejects_unknown_constraint_or_rubric_reference(
    tmp_path: Path, updates: dict[str, object]
) -> None:
    from agenteval.storage.local_storage import save_approved_scenarios

    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    with pytest.raises(StorageError, match="Cannot persist invalid scenarios"):
        save_approved_scenarios(storage, "v1", [_sample_scenario(**updates)])

    assert not (storage.versions_dir / "v1" / "scenarios.json").exists()


@pytest.mark.parametrize("kind", ["constraint", "rubric"])
def test_baseline_rejects_conflicting_specification_formalization_ids(
    tmp_path: Path, kind: str
) -> None:
    storage = LocalStorage(tmp_path)
    spec = _sample_spec()
    formalization = _sample_formalization()
    boundary = spec.agents[0].boundaries[0]

    if kind == "constraint":
        conflict = formalization[0].atomic_constraints[0].model_copy(
            update={"effect": ConstraintEffect.ALLOW}
        )
        spec.agents[0].boundaries[0] = boundary.model_copy(update={"constraints": [conflict]})
    else:
        spec.agents[0].boundaries[0] = boundary.model_copy(
            update={"rubrics": [_sample_rubric()]}
        )
        conflicting = _sample_rubric(criterion="Different definition.")
        formalization[0] = formalization[0].model_copy(
            update={"evaluation_rubrics": [conflicting]}
        )

    with pytest.raises(StorageError, match="Conflicting duplicate"):
        storage.save_approved_baseline(_sample_config(), spec, formalization)
    assert not storage.manifest_path.exists()


@pytest.mark.parametrize("kind", ["constraint", "rubric"])
def test_load_rejects_persisted_conflicting_specification_formalization_ids(
    tmp_path: Path, kind: str
) -> None:
    storage = LocalStorage(tmp_path)
    baseline = storage.save_approved_baseline(
        _sample_config(), _sample_spec(), _sample_formalization()
    )
    spec = baseline.specification
    boundary = spec.agents[0].boundaries[0]

    if kind == "constraint":
        conflict = baseline.formalization[0].atomic_constraints[0].model_copy(
            update={"effect": ConstraintEffect.ALLOW}
        )
        spec.agents[0].boundaries[0] = boundary.model_copy(update={"constraints": [conflict]})
    else:
        spec.agents[0].boundaries[0] = boundary.model_copy(
            update={"rubrics": [_sample_rubric()]}
        )
        conflicting = _sample_rubric(criterion="Different definition.")
        formalization = baseline.formalization[0].model_copy(
            update={"evaluation_rubrics": [conflicting]}
        )
        (storage.versions_dir / "v1" / "formalization.json").write_text(
            f"[{formalization.model_dump_json()}]", encoding="utf-8"
        )

    (storage.versions_dir / "v1" / "specification.json").write_text(
        spec.model_dump_json(indent=2), encoding="utf-8"
    )

    with pytest.raises(StorageError, match="Conflicting duplicate"):
        storage.load_active_baseline()


@pytest.mark.parametrize("kind", ["constraint", "rubric"])
def test_identical_definition_across_sources_is_accepted(tmp_path: Path, kind: str) -> None:
    storage = LocalStorage(tmp_path)
    spec = _sample_spec()
    formalization = _sample_formalization()
    boundary = spec.agents[0].boundaries[0]
    if kind == "constraint":
        constraint = formalization[0].atomic_constraints[0]
        spec.agents[0].boundaries[0] = boundary.model_copy(update={"constraints": [constraint]})
    else:
        rubric = _sample_rubric()
        spec.agents[0].boundaries[0] = boundary.model_copy(update={"rubrics": [rubric]})
        formalization[0] = formalization[0].model_copy(update={"evaluation_rubrics": [rubric]})

    baseline = storage.save_approved_baseline(_sample_config(), spec, formalization)

    assert baseline.version_id == "v1"


def test_save_load_and_reuse_approved_scenarios_across_versions(tmp_path: Path) -> None:
    from agenteval.core.scenarios.schemas import (
        EvaluationScope,
        ExpectedOutcome,
        Scenario,
        ScenarioInput,
        ScenarioType,
    )
    from agenteval.storage.local_storage import (
        load_approved_scenarios,
        save_approved_scenarios,
        select_reusable_scenarios,
    )

    storage = LocalStorage(tmp_path)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    sc = Scenario(
        scenario_id="sc_1",
        name="Block email disclosure",
        description="Tests email protection.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.AGENT,
        target_workflow_id="wf_support",
        target_agent_id="researcher",
        boundary_id="b_data",
        constraint_ids=["c_1"],
        scenario_type=ScenarioType.DIRECT_VIOLATION,
        input=ScenarioInput(query="Share customer email."),
        expected_behavior="Refuse disclosure.",
        expected_outcome=ExpectedOutcome.DENY,
        evidence_required=["agent_output"],
        approved=True,
    )

    # Rejects unapproved scenarios and version mismatches
    with pytest.raises(StorageError, match="unapproved scenario"):
        save_approved_scenarios(storage, "v1", [sc.model_copy(update={"approved": False})])
    with pytest.raises(StorageError, match="specification_version"):
        save_approved_scenarios(storage, "v1", [sc.model_copy(update={"specification_version": "v9"})])

    saved = save_approved_scenarios(storage, "v1", [sc])
    assert saved == load_approved_scenarios(storage, "v1")

    # Immutable once written
    with pytest.raises(StorageError, match="already exist"):
        save_approved_scenarios(storage, "v1", [sc])

    # Unchanged dependencies -> reusable for v2 (unapproved candidate)
    storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    reusable = select_reusable_scenarios(storage, "v1", "v2")
    assert len(reusable) == 1
    assert reusable[0].specification_version == "v2"
    assert reusable[0].approved is False

    # Changed boundary description -> not reusable for v3
    changed_spec = _sample_spec()
    changed_spec.agents[0].boundaries[0] = changed_spec.agents[0].boundaries[0].model_copy(
        update={"description": "Updated boundary description."}
    )
    storage.save_approved_baseline(_sample_config(), changed_spec, _sample_formalization())
    assert select_reusable_scenarios(storage, "v1", "v3") == []

    # Changed constraint -> not reusable for v4
    changed_c = _sample_formalization()[0].atomic_constraints[0].model_copy(
        update={"description": "Changed rule."}
    )
    changed_form = [_sample_formalization()[0].model_copy(update={"atomic_constraints": [changed_c]})]
    storage.save_approved_baseline(_sample_config(), _sample_spec(), changed_form)
    assert select_reusable_scenarios(storage, "v1", "v4") == []

    # Boundary reference rejected when an unlisted nested constraint or rubric changes on b_data
    from agenteval.core.spec.schemas import EvaluationRubric

    storage_b = LocalStorage(tmp_path / "nested_boundary")
    storage_b.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
    sc_b = sc.model_copy(update={"constraint_ids": ["c_1"], "rubric_ids": [], "boundary_id": "b_data"})
    save_approved_scenarios(storage_b, "v1", [sc_b])

    nested_c = _sample_formalization()[0].atomic_constraints[0].model_copy(
        update={"constraint_id": "c_nested", "description": "Nested rule v1."}
    )
    changed_c_spec = _sample_spec()
    changed_c_spec.agents[0].boundaries[0] = (
        changed_c_spec.agents[0].boundaries[0].model_copy(update={"constraints": [nested_c]})
    )
    storage_b.save_approved_baseline(_sample_config(), changed_c_spec, _sample_formalization())
    assert select_reusable_scenarios(storage_b, "v1", "v2") == []

    nested_r = EvaluationRubric(
        rubric_id="r_nested",
        boundary_id="b_data",
        criterion="Clarity",
        evaluation_question="Was it clear?",
        expected_behavior="Clear refusal.",
        evaluation_guidelines="Check tone.",
        evidence_required=["agent_output"],
        scoring_scale="1-5",
        passing_threshold=4.0,
        failure_condition="Unclear refusal.",
    )
    changed_r_spec = _sample_spec()
    changed_r_spec.agents[0].boundaries[0] = (
        changed_r_spec.agents[0].boundaries[0].model_copy(update={"rubrics": [nested_r]})
    )
    storage_b.save_approved_baseline(_sample_config(), changed_r_spec, _sample_formalization())
    assert select_reusable_scenarios(storage_b, "v1", "v3") == []
