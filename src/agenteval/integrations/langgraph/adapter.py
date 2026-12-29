from typing import Any

from langgraph.pregel import Pregel


class IsolatedAgentUnsupportedError(RuntimeError):
    """Raised when a compiled LangGraph workflow cannot run an agent node in isolation."""


def invoke_isolated_agent(
    workflow: Pregel[Any, Any, Any, Any],
    node_names: list[str],
    state: dict[str, Any],
    config: dict[str, Any],
) -> Any:
    """Adapter contract for isolated targeted-agent execution on a LangGraph workflow.

    Standard ``Pregel`` graphs do not expose a public, graph-isolated single-node
    execution API without traversing graph edges. Unless a workflow or adapter
    provides an explicit isolation mechanism, this raises
    ``IsolatedAgentUnsupportedError`` rather than invoking internal ``nodes`` directly.
    """
    raise IsolatedAgentUnsupportedError(
        f"Compiled LangGraph workflow ({type(workflow).__name__}) does not support "
        f"reliable isolated execution for nodes {node_names}."
    )
