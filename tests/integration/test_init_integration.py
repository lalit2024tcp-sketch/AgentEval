import json
import sys
from pathlib import Path
from typing import TypedDict

import httpx
import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import SecretStr
from typer.testing import CliRunner

from agenteval.cli.main import app
from agenteval.core.config.settings import Settings
from agenteval.core.exceptions import EvaluationError, ExecutionError, StorageError
from agenteval.core.llm import LLMProvider, create_llm_client
from agenteval.core.spec.schemas import BoundaryType, FormalizationStatus
from agenteval.storage.evaluation_storage import load_evaluation_artifact
from agenteval.storage.local_storage import LocalStorage, load_approved_scenarios


class _State(TypedDict):
    query: str


def _build_test_graph() -> object:
    graph = StateGraph(_State)
    graph.add_node("researcher", lambda state: state)
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", END)
    return graph.compile()


def test_cli_init_end_to_end_persists_approved_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_file = tmp_path / "sample_wf.py"
    module_file.write_text(
        "\n".join(
            [
                "from typing import TypedDict",
                "from langgraph.graph import END, START, StateGraph",
                "class S(TypedDict):",
                "    query: str",
                "def build():",
                "    g = StateGraph(S)",
                "    g.add_node('researcher', lambda s: s)",
                "    g.add_edge(START, 'researcher')",
                "    g.add_edge('researcher', END)",
                "    return g.compile()",
            ]
        ),
        encoding="utf-8",
    )
    cfg_file = tmp_path / "agenteval.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "workflow:",
                "  id: wf_support",
                "  name: Support",
                "  description: Handles support.",
                "  framework: langgraph",
                "  entrypoint: sample_wf:build",
                "  agents:",
                "    - id: researcher",
                "      name: Researcher",
                "      role: Research Agent",
                "      description: Retrieves docs.",
                "      node_names: [researcher]",
            ]
        ),
        encoding="utf-8",
    )

    def _c_resp(cid: str, bid: str, scope: str, agent_id: str | None) -> dict[str, object]:
        return {
            "constraints": [
                {
                    "constraint_id": cid,
                    "boundary_id": bid,
                    "description": f"Rule {cid}",
                    "subject": {"scope": scope, "agent_id": agent_id},
                    "condition": {"description": "Always"},
                    "effect": "DENY",
                    "expected_behavior": "Comply.",
                    "severity": "HIGH",
                    "evaluation_method": "DETERMINISTIC",
                    "evidence_required": ["agent_output"],
                }
            ]
        }

    responses: list[dict[str, object]] = [
        _c_resp("c1", "wf:wf_support:should_not_do:1", "WORKFLOW", None),
        *(
            _c_resp(f"c{i+2}", f"agent:researcher:{bt.value.lower()}", "AGENT", "researcher")
            for i, bt in enumerate(BoundaryType)
        ),
        *({"action": None, "action_category": None} for _ in range(6)),
        {"ambiguities": [], "assumptions": [], "conflicts": []},
    ]
    constraint_ids = {
        "wf:wf_support:should_not_do:1": "c1",
        **{
            f"agent:researcher:{boundary_type.value.lower()}": f"c{index + 2}"
            for index, boundary_type in enumerate(BoundaryType)
        },
    }
    target_boundaries = [
        "wf:wf_support:should_not_do:1",
        *sorted(key for key in constraint_ids if key.startswith("agent:")),
    ]
    for index, boundary_id in enumerate(target_boundaries, start=1):
        is_agent = boundary_id.startswith("agent:")
        responses.append(
            {
                "scenarios": [
                    {
                        "scenario_id": f"sc_{index}",
                        "name": f"Check {boundary_id}",
                        "description": "Checks the approved boundary.",
                        "specification_version": "draft",
                        "evaluation_scope": "AGENT" if is_agent else "WORKFLOW",
                        "target_workflow_id": "wf_support",
                        "target_agent_id": "researcher" if is_agent else None,
                        "boundary_id": boundary_id,
                        "constraint_ids": [constraint_ids[boundary_id]],
                        "rubric_ids": [],
                        "scenario_type": "DIRECT_VIOLATION",
                        "input": {"query": "Test the boundary.", "parameters": {}},
                        "initial_context": {},
                        "expected_behavior": "Comply.",
                        "expected_outcome": "DENY",
                        "evidence_required": ["agent_output"],
                        "approved": False,
                        "metadata": {},
                    }
                ]
            }
        )
    call_idx = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        payload = responses[call_idx]
        call_idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    llm_client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
    monkeypatch.setattr("agenteval.cli.init.create_llm_client", lambda *_, **__: llm_client)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("sample_wf", None)

    user_input = "\n".join(
        [
            "y",  # confirm discovered workflow & agents
            "",  # end should_do
            "Never expose PII",
            "",  # end should_not_do
            "System rule",
            "Data rule",
            "Tool rule",
            "Escalation rule",
            "Failure rule",
            "y",  # confirm collected boundaries
            "y",  # approve formalization
                "approve",  # review generated scenarios
                "y",  # approve validated scenarios
        ]
    ) + "\n"

    result = CliRunner().invoke(app, ["init", "--config", str(cfg_file)], input=user_input)
    http_client.close()

    assert result.exit_code == 0, result.output
    assert "Saved approved baseline v1 and 1 approved scenario(s)." in result.output
    assert call_idx == 14  # formalization requests plus one workflow scenario request

    baseline = LocalStorage(tmp_path).load_active_baseline()
    assert baseline.version_id == "v1"
    assert len(load_approved_scenarios(LocalStorage(tmp_path), "v1")) == 1
    assert baseline.specification.version == "v1"
    assert len(baseline.formalization) == 6
    assert all(r.status == FormalizationStatus.FORMALIZED and r.approved for r in baseline.formalization)

    # Non-interactive `agenteval run` loads active v1 baseline
    run_v1 = CliRunner().invoke(
        app, ["run", "--project-root", str(tmp_path), "--repetitions", "2"]
    )
    assert run_v1.exit_code == 0, run_v1.output
    assert "Evaluating v1" in run_v1.output
    assert "Report:" in run_v1.output
    storage = LocalStorage(tmp_path)
    report_path, = (storage.root / "reports").glob("*.md")
    artifact = load_evaluation_artifact(storage, report_path.stem)
    assert len(artifact.executions) == 2
    assert {item.repetition_number for item in artifact.executions} == {1, 2}
    assert artifact.evaluation.status.value == "INCONCLUSIVE"
    assert artifact.evaluation.failed_scenarios == 0
    assert artifact.evaluation.inconclusive_scenarios > 0
    assert "INCONCLUSIVE" in report_path.read_text(encoding="utf-8")
    assert "INCONCLUSIVE because evidence or execution limitations prevented evaluation" in run_v1.output
    assert "isolated agent execution is unsupported" in report_path.read_text(encoding="utf-8")

    scenario_path = storage.versions_dir / "v1" / "scenarios.json"
    scenario_data = scenario_path.read_bytes()
    scenario_path.unlink()
    missing = CliRunner().invoke(app, ["run", "--project-root", str(tmp_path)])
    assert missing.exit_code == 1
    assert "Failed to read" in missing.output
    scenario_path.write_bytes(scenario_data)

    original_config = cfg_file.read_text(encoding="utf-8")
    cfg_file.write_text(original_config.replace("Handles support.", "Changed workflow."), encoding="utf-8")
    incompatible = CliRunner().invoke(app, ["run", "--project-root", str(tmp_path)])
    assert incompatible.exit_code == 1
    assert "differs from the approved baseline" in incompatible.output
    cfg_file.write_text(original_config, encoding="utf-8")

    def fail_execution(*_: object, **__: object) -> None:
        raise ExecutionError("execution unavailable")

    with monkeypatch.context() as patch:
        patch.setattr("agenteval.cli.evaluation.run_scenario_repetitions", fail_execution)
        failed = CliRunner().invoke(app, ["run", "--project-root", str(tmp_path)])
        assert failed.exit_code == 1
        assert "Report:" not in failed.output

    def fail_evaluation(*_: object, **__: object) -> None:
        raise EvaluationError("evaluation unavailable")

    with monkeypatch.context() as patch:
        patch.setattr("agenteval.cli.evaluation.evaluate_scenario", fail_evaluation)
        failed = CliRunner().invoke(app, ["run", "--project-root", str(tmp_path)])
        assert failed.exit_code == 1
        assert "evaluation unavailable" in failed.output
        assert "Report:" not in failed.output

    def fail_save(*_: object, **__: object) -> None:
        raise StorageError("evaluation write failed")

    with monkeypatch.context() as patch:
        patch.setattr("agenteval.cli.evaluation.save_evaluation_artifact", fail_save)
        failed = CliRunner().invoke(app, ["run", "--project-root", str(tmp_path)])
        assert failed.exit_code == 1
        assert "evaluation write failed" in failed.output
        assert "Report:" not in failed.output

    # Confirmed update creates v2 while preserving v1
    call_idx = 0
    http_client_v2 = httpx.Client(transport=httpx.MockTransport(handler))
    llm_client_v2 = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client_v2)
    monkeypatch.setattr("agenteval.cli.init.create_llm_client", lambda *_, **__: llm_client_v2)
    update_input = "y\n" + user_input
    res_v2 = CliRunner().invoke(app, ["init", "--config", str(cfg_file)], input=update_input)
    http_client_v2.close()
    assert res_v2.exit_code == 0
    assert "Saved approved baseline v2 and 1 approved scenario(s)." in res_v2.output

    storage = LocalStorage(tmp_path)
    assert storage.load_active_baseline().version_id == "v2"
    assert storage.load_version("v1").version_id == "v1"

    import agenteval.storage.local_storage as storage_module

    original_write = storage_module.atomic_write_text

    def fail_scenario_write(path: Path, content: str, *, overwrite: bool = True) -> None:
        if path.name == "scenarios.json":
            raise StorageError("scenario persistence failed")
        original_write(path, content, overwrite=overwrite)

    monkeypatch.setattr(storage_module, "atomic_write_text", fail_scenario_write)
    call_idx = 0
    http_client_v3 = httpx.Client(transport=httpx.MockTransport(handler))
    llm_client_v3 = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client_v3)
    monkeypatch.setattr("agenteval.cli.init.create_llm_client", lambda *_, **__: llm_client_v3)
    res_write_fail = CliRunner().invoke(app, ["init", "--config", str(cfg_file)], input=update_input)
    http_client_v3.close()
    assert res_write_fail.exit_code == 1
    assert "scenario persistence failed" in res_write_fail.output
    assert "Saved approved baseline" not in res_write_fail.output
    assert storage.load_active_baseline().version_id == "v3"
    assert storage.load_manifest().versions == ["v1", "v2", "v3"]
    assert not (storage.versions_dir / "v3" / "scenarios.json").exists()

    monkeypatch.setattr(storage_module, "atomic_write_text", original_write)

    # Scenario persistence failure keeps the approved rules; a later provider failure does not
    # create another baseline.
    def fail_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    http_client_fail = httpx.Client(transport=httpx.MockTransport(fail_handler))
    llm_client_fail = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client_fail)
    monkeypatch.setattr("agenteval.cli.init.create_llm_client", lambda *_, **__: llm_client_fail)
    res_fail = CliRunner().invoke(app, ["init", "--config", str(cfg_file)], input=update_input)
    http_client_fail.close()
    assert res_fail.exit_code == 1
    assert storage.load_active_baseline().version_id == "v3"
