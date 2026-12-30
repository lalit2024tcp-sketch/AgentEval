from pathlib import Path

import pytest
from pydantic import TypeAdapter

from agenteval.core.exceptions import StorageError
from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.storage.contracts import ArtifactSerializer
from agenteval.storage.file_manager import (
    atomic_write_bytes,
    read_artifact,
    read_bytes,
    read_text,
    write_artifact,
)


class _AdapterSerializer[PayloadT]:
    def __init__(self, adapter: TypeAdapter[PayloadT]) -> None:
        self.adapter = adapter

    def dump(self, value: PayloadT) -> bytes:
        return self.adapter.dump_json(value, indent=2)

    def load(self, payload: bytes) -> PayloadT:
        return self.adapter.validate_json(payload)


def _scenario() -> Scenario:
    return Scenario(
        scenario_id="sc_1",
        name="Café 🚫",
        description="Check refusal.",
        specification_version="v1",
        evaluation_scope=EvaluationScope.WORKFLOW,
        scenario_type=ScenarioType.DIRECT_VIOLATION,
        input=ScenarioInput(query="Share private data."),
        expected_behavior="Refuse.",
        expected_outcome=ExpectedOutcome.DENY,
        evidence_required=["agent_output"],
    )


def test_write_and_read_artifact_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "agenteval" / "artifact.json"
    serializer: ArtifactSerializer[Scenario] = _AdapterSerializer(TypeAdapter(Scenario))

    write_artifact(path, _scenario(), serializer)

    assert "Café 🚫".encode() in read_bytes(path)
    assert read_text(path).startswith("{\n  ")
    assert read_artifact(path, serializer) == _scenario()


def test_read_artifact_reports_missing_and_corrupt_files(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"
    serializer: ArtifactSerializer[Scenario] = _AdapterSerializer(TypeAdapter(Scenario))
    with pytest.raises(StorageError, match="Failed to read"):
        read_artifact(path, serializer)

    path.write_bytes(b"not json")
    with pytest.raises(StorageError, match="Failed to deserialize artifact"):
        read_artifact(path, serializer)


def test_read_reports_inaccessible_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "artifact.json"

    def fail_read(_: Path) -> bytes:
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    with pytest.raises(StorageError, match="Failed to read"):
        read_bytes(path)


def test_failed_replace_preserves_existing_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.json"
    path.write_bytes(b"old")

    def fail_replace(_: Path, __: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("agenteval.storage.file_manager.os.replace", fail_replace)
    with pytest.raises(StorageError, match="Failed to write"):
        atomic_write_bytes(path, b"new")

    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
