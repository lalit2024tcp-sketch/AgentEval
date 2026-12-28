from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

from agenteval.core.exceptions import IntegrationError
from agenteval.integrations.langgraph.node_discovery import discover_nodes


def test_discover_nodes_excludes_framework_nodes() -> None:
    graph: StateGraph[dict[str, Any]] = StateGraph(dict)
    graph.add_node("query_analyzer", lambda s: s)
    graph.add_node("researcher", lambda s: s)
    graph.add_edge(START, "query_analyzer")
    graph.add_edge("query_analyzer", "researcher")
    graph.add_edge("researcher", END)
    compiled = graph.compile()

    nodes = discover_nodes(compiled)
    assert nodes == ["query_analyzer", "researcher"]
    assert START not in nodes
    assert END not in nodes


def test_discover_nodes_rejects_invalid_workflow() -> None:
    uncompiled: StateGraph[dict[str, Any]] = StateGraph(dict)
    with pytest.raises(IntegrationError, match="compiled LangGraph workflow"):
        discover_nodes(uncompiled)  # type: ignore[arg-type]

    with pytest.raises(IntegrationError, match="compiled LangGraph workflow"):
        discover_nodes("not_a_workflow")  # type: ignore[arg-type]
