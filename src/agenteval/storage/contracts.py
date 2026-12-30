"""Names and typing contracts for local artifact storage; no file I/O lives here."""

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Protocol, TypeVar
from urllib.parse import quote

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


class ArtifactSerializer(Protocol[ModelT]):
    """Serialization boundary for an existing validated Pydantic schema."""

    def dump(self, value: ModelT) -> bytes: ...

    def load(self, payload: bytes) -> ModelT: ...


class ArtifactMetadata(Protocol):
    """Common identity and provenance fields required from persisted artifacts."""

    @property
    def artifact_id(self) -> str: ...

    @property
    def specification_version(self) -> str: ...

    @property
    def metadata(self) -> Mapping[str, object]: ...


# Paths are relative to <project-root>/agenteval. IDs come from the domain schemas.
MANIFEST_PATH = PurePosixPath("manifest.json")
VERSIONS_DIR = PurePosixPath("versions")
BASELINE_FILES = ("config.json", "specification.json", "formalization.json")
SCENARIO_FILE = "scenarios.json"
EVALUATION_DIR = PurePosixPath("evaluations")
REPORT_DIR = PurePosixPath("reports")


def scenario_path(version_id: str) -> PurePosixPath:
    """Return the established version-local scenario artifact path."""
    return VERSIONS_DIR / version_id / SCENARIO_FILE


def evaluation_path(evaluation_id: str) -> PurePosixPath:
    """Return the canonical path for an evaluation artifact."""
    return EVALUATION_DIR / f"{quote(evaluation_id, safe='')}.json"


def report_path(evaluation_id: str) -> PurePosixPath:
    """Return the canonical path for a report associated with an evaluation."""
    return REPORT_DIR / f"{quote(evaluation_id, safe='')}.json"
