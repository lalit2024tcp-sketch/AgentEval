import sys
import types
from typing import Any

import pytest
from langgraph.graph import StateGraph
from langgraph.pregel import Pregel

from agenteval.core.config.schemas import AgentConfig, WorkflowConfig
from agenteval.core.exceptions import IntegrationError
from agenteval.integrations.langgraph.workflow_loader import load_workflow


def _workflow_config(entrypoint: str) -> WorkflowConfig:
    return WorkflowConfig(
        id="test_wf",
        name="Test Workflow",
        description="Test workflow description.",
        framework="langgraph",
        entrypoint=entrypoint,
        agents=[
            AgentConfig(
                id="agent_1",
                name="Agent 1",
                role="Worker",
                description="Handles work.",
                node_names=["node_a"],
            )
        ],
    )


def _build_valid_graph() -> Pregel[Any, Any, Any, Any]:
    graph: StateGraph[dict[str, Any]] = StateGraph(dict)
    graph.add_node("node_a", lambda state: state)
    graph.set_entry_point("node_a")
    return graph.compile()


def test_load_workflow_success(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("dummy_valid_wf")
    module.build_workflow = _build_valid_graph  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dummy_valid_wf", module)

    workflow = load_workflow(_workflow_config("dummy_valid_wf:build_workflow"))
    assert isinstance(workflow, Pregel)


def test_workflow_node_can_import_sibling_module_at_runtime(tmp_path) -> None:
    (tmp_path / "sibling_value.py").write_text("VALUE = 'loaded'\n", encoding="utf-8")
    (tmp_path / "runtime_workflow.py").write_text(
        "from langgraph.graph import END, START, StateGraph\n"
        "def node(state):\n"
        "    from sibling_value import VALUE\n"
        "    return {'answer': VALUE}\n"
        "def build():\n"
        "    graph = StateGraph(dict)\n"
        "    graph.add_node('node', node)\n"
        "    graph.add_edge(START, 'node')\n"
        "    graph.add_edge('node', END)\n"
        "    return graph.compile()\n",
        encoding="utf-8",
    )
    config = _workflow_config("runtime_workflow:build")

    workflow = load_workflow(config, project_root=tmp_path)

    assert workflow.invoke({}) == {"answer": "loaded"}
    assert str(tmp_path.resolve()) in sys.path


def test_load_workflow_missing_module() -> None:
    with pytest.raises(IntegrationError, match="Failed to import workflow module"):
        load_workflow(_workflow_config("nonexistent_module_xyz:build"))


def test_load_workflow_missing_attribute(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("dummy_no_attr")
    monkeypatch.setitem(sys.modules, "dummy_no_attr", module)

    with pytest.raises(IntegrationError, match="not found in module"):
        load_workflow(_workflow_config("dummy_no_attr:missing_fn"))


def test_load_workflow_not_callable(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("dummy_not_callable")
    module.not_a_fn = "hello"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dummy_not_callable", module)

    with pytest.raises(IntegrationError, match="not callable"):
        load_workflow(_workflow_config("dummy_not_callable:not_a_fn"))


def test_load_workflow_factory_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_factory() -> None:
        raise RuntimeError("boom")

    module = types.ModuleType("dummy_broken_wf")
    module.broken_factory = broken_factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dummy_broken_wf", module)

    with pytest.raises(IntegrationError, match="raised an error"):
        load_workflow(_workflow_config("dummy_broken_wf:broken_factory"))


def test_load_workflow_invalid_return_type(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("dummy_bad_return")
    module.build_bad = lambda: {"not": "a graph"}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dummy_bad_return", module)

    with pytest.raises(IntegrationError, match="compiled LangGraph workflow"):
        load_workflow(_workflow_config("dummy_bad_return:build_bad"))
