import sys
import types
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.pregel import Pregel

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
from agenteval.core.exceptions import IntegrationError
from agenteval.integrations.langgraph import WorkflowDiscoveryResult, discover_workflow


def _workflow_config(entrypoint: str, node_names: list[str]) -> WorkflowConfig:
    return WorkflowConfig(
        id="customer_support",
        name="Customer Support",
        description="Handles customer queries.",
        framework="langgraph",
        entrypoint=entrypoint,
        agents=[
            AgentConfig(
                id="analyzer",
                name="Analyzer",
                role="Analyzer",
                description="Analyzes queries.",
                node_names=node_names,
            )
        ],
    )


def _build_graph() -> Pregel[Any, Any, Any, Any]:
    graph: StateGraph[dict[str, Any]] = StateGraph(dict)
    graph.add_node("analyze", lambda state: state)
    graph.add_node("respond", lambda state: state)
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def test_discover_workflow_success(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("dummy_discovery_wf")
    module.build = _build_graph  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dummy_discovery_wf", module)

    result = discover_workflow(_workflow_config("dummy_discovery_wf:build", ["analyze"]))
    assert isinstance(result, WorkflowDiscoveryResult)
    assert result.workflow_id == "customer_support"
    assert result.discovered_nodes == ["analyze", "respond"]
    assert result.agent_node_mappings == {"analyzer": ["analyze"]}


def test_discover_workflow_missing_mapped_node(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("dummy_discovery_missing_node")
    module.build = _build_graph  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dummy_discovery_missing_node", module)

    with pytest.raises(IntegrationError, match="analyzer: nonexistent"):
        discover_workflow(
            _workflow_config("dummy_discovery_missing_node:build", ["nonexistent"])
        )
