import tempfile
from pathlib import Path
from typing import Any, Self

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
    atomic_write_text,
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


def test_raw_byte_and_text_writes(tmp_path: Path) -> None:
    byte_path = tmp_path / "raw.bin"
    text_path = tmp_path / "raw.txt"

    atomic_write_bytes(byte_path, b"\x00local bytes")
    atomic_write_text(text_path, "Café 🚫")

    assert byte_path.read_bytes() == b"\x00local bytes"
    assert text_path.read_bytes() == "Café 🚫".encode()
    assert read_text(text_path) == "Café 🚫"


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


def test_serializer_failure_preserves_existing_file_without_temp(
    tmp_path: Path,
) -> None:
    class FailingSerializer:
        def dump(self, value: Scenario) -> bytes:
            raise ValueError("cannot serialize")

        def load(self, payload: bytes) -> Scenario:
            raise NotImplementedError

    path = tmp_path / "artifact.json"
    path.write_bytes(b"old")
    with pytest.raises(StorageError, match="Failed to serialize artifact"):
        write_artifact(path, _scenario(), FailingSerializer())

    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


def test_temporary_write_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_named_temporary_file = tempfile.NamedTemporaryFile

    class FailingWriter:
        def __init__(self, handle: Any) -> None:
            self.handle = handle
            self.name = handle.name

        def __enter__(self) -> Self:
            self.handle.__enter__()
            return self

        def __exit__(self, *args: object) -> Any:
            return self.handle.__exit__(*args)

        def write(self, content: bytes) -> int:
            raise OSError("temporary write failed")

    def failing_temp_file(*args: Any, **kwargs: Any) -> FailingWriter:
        return FailingWriter(real_named_temporary_file(*args, **kwargs))

    path = tmp_path / "artifact.json"
    path.write_bytes(b"old")
    monkeypatch.setattr(
        "agenteval.storage.file_manager.tempfile.NamedTemporaryFile", failing_temp_file
    )
    with pytest.raises(StorageError, match="temporary write failed"):
        atomic_write_bytes(path, b"new")

    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


def test_fsync_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.json"
    path.write_bytes(b"old")

    def fail_fsync(_: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr("agenteval.storage.file_manager.os.fsync", fail_fsync)
    with pytest.raises(StorageError, match="fsync failed"):
        atomic_write_bytes(path, b"new")

    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
