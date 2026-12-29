from pathlib import Path

import pytest

from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig
from agenteval.core.exceptions import StorageError
from agenteval.core.spec.schemas import (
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
        should_do=["Cite sources"],
        should_not_do=["Expose PII"],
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


def test_save_and_load_versions_preserves_history(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    v1 = storage.save_approved_baseline(_sample_config(), _sample_spec(), _sample_formalization())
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
