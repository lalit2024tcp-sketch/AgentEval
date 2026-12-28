from typing import Any

from langgraph.constants import END, START
from langgraph.pregel import Pregel

from agenteval.core.exceptions import IntegrationError

_FRAMEWORK_NODES = frozenset({START, END})


def discover_nodes(workflow: Pregel[Any, Any, Any, Any]) -> list[str]:
    """Return user-defined node names from a compiled LangGraph workflow."""
    if not isinstance(workflow, Pregel):
        raise IntegrationError(
            f"Expected a compiled LangGraph workflow, got {type(workflow).__name__}."
        )

    return [name for name in workflow.nodes if name not in _FRAMEWORK_NODES]
