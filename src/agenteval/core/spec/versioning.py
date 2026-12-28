from agenteval.core.exceptions import SpecificationError
from agenteval.core.spec.schemas import WorkflowSpecification


class SpecificationVersionStore:
    """In-memory store for immutable, versioned WorkflowSpecification snapshots."""

    def __init__(self) -> None:
        self._versions: dict[str, WorkflowSpecification] = {}
        self._order: list[str] = []

    def create_version(self, spec: WorkflowSpecification) -> WorkflowSpecification:
        """Create a new versioned snapshot while preserving all prior versions."""
        version_id = f"v{len(self._order) + 1}"
        snapshot = spec.model_copy(deep=True, update={"version": version_id})
        self._versions[version_id] = snapshot
        self._order.append(version_id)
        return snapshot.model_copy(deep=True)

    def get_version(self, version_id: str) -> WorkflowSpecification:
        """Retrieve a specific specification version snapshot."""
        snapshot = self._versions.get(version_id)
        if snapshot is None:
            raise SpecificationError(f"Specification version {version_id!r} not found.")
        return snapshot.model_copy(deep=True)

    def get_latest(self) -> WorkflowSpecification:
        """Retrieve the most recently created specification version."""
        if not self._order:
            raise SpecificationError("No specification versions exist.")
        return self._versions[self._order[-1]].model_copy(deep=True)

    def list_versions(self) -> list[str]:
        """Return version identifiers in creation order."""
        return list(self._order)
