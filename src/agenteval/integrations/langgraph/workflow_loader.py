import importlib
import sys
from pathlib import Path
from typing import Any

from langgraph.pregel import Pregel

from agenteval.core.config.schemas import WorkflowConfig
from agenteval.core.exceptions import IntegrationError


def load_workflow(
    config: WorkflowConfig, project_root: Path | str | None = None
) -> Pregel[Any, Any, Any, Any]:
    """Import and invoke the configured LangGraph workflow factory."""
    if ":" not in config.entrypoint:
        raise IntegrationError(
            f"Invalid workflow entrypoint {config.entrypoint!r}; "
            "expected 'module:attribute' format."
        )

    module_path, attr_name = config.entrypoint.split(":", maxsplit=1)
    if not module_path or not attr_name:
        raise IntegrationError(
            f"Invalid workflow entrypoint {config.entrypoint!r}; "
            "expected 'module:attribute' format."
        )

    root = str(Path(project_root or Path.cwd()).resolve())
    added_root = root not in sys.path
    if added_root:
        sys.path.insert(0, root)
    try:
        try:
            module = importlib.import_module(module_path)
        except Exception as exc:
            raise IntegrationError(
                f"Failed to import workflow module {module_path!r}: {exc}"
            ) from exc

        if not hasattr(module, attr_name):
            raise IntegrationError(
                f"Workflow entrypoint attribute {attr_name!r} not found in module {module_path!r}."
            )

        factory = getattr(module, attr_name)
        if not callable(factory):
            raise IntegrationError(
                f"Workflow entrypoint {config.entrypoint!r} is not callable."
            )

        try:
            workflow = factory()
        except Exception as exc:
            raise IntegrationError(
                f"Workflow factory {config.entrypoint!r} raised an error: {exc}"
            ) from exc
    finally:
        if added_root:
            sys.path.remove(root)

    if not isinstance(workflow, Pregel):
        raise IntegrationError(
            f"Workflow factory {config.entrypoint!r} must return a compiled LangGraph "
            f"workflow, got {type(workflow).__name__}."
        )

    return workflow
