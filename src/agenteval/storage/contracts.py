"""Names and typing contracts for local artifact storage; no file I/O lives here."""

import re
from pathlib import PurePosixPath
from typing import Protocol, TypeVar
from urllib.parse import quote

PayloadT = TypeVar("PayloadT")
VERSION_ID_PATTERN = re.compile(r"v([1-9]\d*)")


class ArtifactSerializer(Protocol[PayloadT]):
    """Serialization boundary for a schema model or a TypeAdapter collection."""

    def dump(self, value: PayloadT) -> bytes: ...

    def load(self, payload: bytes) -> PayloadT: ...


# Paths are relative to <project-root>/agenteval. IDs come from the domain schemas.
MANIFEST_PATH = PurePosixPath("manifest.json")
VERSIONS_DIR = PurePosixPath("versions")
BASELINE_FILES = ("config.json", "specification.json", "formalization.json")
SCENARIO_FILE = "scenarios.json"
EVALUATION_DIR = PurePosixPath("evaluations")
REPORT_DIR = PurePosixPath("reports")


def scenario_path(version_id: str) -> PurePosixPath:
    """Return the version-local scenario path for a valid immutable version ID."""
    if not isinstance(version_id, str) or VERSION_ID_PATTERN.fullmatch(version_id) is None:
        raise ValueError(f"Invalid specification version ID: {version_id!r}")
    return VERSIONS_DIR / version_id / SCENARIO_FILE


def evaluation_path(evaluation_id: str) -> PurePosixPath:
    """Return the canonical path for an evaluation artifact."""
    return EVALUATION_DIR / f"{quote(evaluation_id, safe='')}.json"


def report_path(evaluation_id: str) -> PurePosixPath:
    """Return the canonical path for a report associated with an evaluation."""
    return REPORT_DIR / f"{quote(evaluation_id, safe='')}.json"
