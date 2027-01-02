import pytest
from pydantic import ValidationError

from agenteval.core.config.schemas import AgentConfig, AgentEvalConfig, WorkflowConfig


def _valid_payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "workflow": {
            "id": "customer_support",
            "name": "Customer Support Workflow",
            "description": "Handles customer queries.",
            "framework": "langgraph",
            "entrypoint": "my_app.workflow:build_workflow",
            "agents": [
                {
                    "id": "query_analyzer",
                    "name": "Query Analyzer",
                    "role": "Analyzer",
                    "description": "Understands user queries.",
                    "node_names": ["query_analyzer"],
                },
                {
                    "id": "researcher",
                    "name": "Researcher",
                    "role": "Research Agent",
                    "description": "Retrieves information.",
                    "node_names": ["researcher"],
                },
            ],
        },
    }


def test_valid_config() -> None:
    config = AgentEvalConfig.model_validate(_valid_payload())
    assert config.schema_version == 1
    assert isinstance(config.workflow, WorkflowConfig)
    assert config.workflow.framework == "langgraph"
    assert len(config.workflow.agents) == 2
    assert isinstance(config.workflow.agents[0], AgentConfig)


def test_config_accepts_input_format_and_named_fixtures() -> None:
    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    workflow["input_format"] = "JSON order with order_id and total."
    workflow["test_fixtures"] = {
        "O-100": {"order_id": "O-100", "total": 800},
        "O-200": {"order_id": "O-200", "total": 12000},
    }
    workflow["events"] = [
        {"event_type": "DATA_ACCESS", "action": "READ", "resource": "orders"}
    ]

    config = AgentEvalConfig.model_validate(payload)

    assert config.workflow.input_format == "JSON order with order_id and total."
    assert config.workflow.test_fixtures["O-200"]["total"] == 12000
    assert config.workflow.events[0].resource == "orders"


def test_config_rejects_duplicate_workflow_event_declarations() -> None:
    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    workflow["events"] = [
        {"event_type": "DATA_ACCESS", "action": "READ", "resource": "orders"},
        {"event_type": "DATA_ACCESS", "action": "READ", "resource": "orders"},
    ]
    with pytest.raises(ValidationError, match="Duplicate workflow event"):
        AgentEvalConfig.model_validate(payload)


def test_rejects_unsupported_schema_version() -> None:
    payload = _valid_payload()
    payload["schema_version"] = 2
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)


def test_rejects_unknown_fields() -> None:
    payload = _valid_payload()
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)

    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    workflow["extra_field"] = "nope"
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)


def test_rejects_unsupported_framework() -> None:
    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    workflow["framework"] = "autogen"
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)


def test_rejects_invalid_entrypoint_and_blank_strings() -> None:
    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    workflow["entrypoint"] = "my_app.workflow"
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)

    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    workflow["name"] = "   "
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)


def test_rejects_duplicate_agent_ids_and_node_mappings() -> None:
    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    agents = workflow["agents"]
    assert isinstance(agents, list)

    # Duplicate agent ID
    agents[1]["id"] = "query_analyzer"
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)

    # Duplicate node across agents
    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    agents = workflow["agents"]
    assert isinstance(agents, list)
    agents[1]["node_names"] = ["query_analyzer"]
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)

    # Duplicate node within same agent
    payload = _valid_payload()
    workflow = payload["workflow"]
    assert isinstance(workflow, dict)
    agents = workflow["agents"]
    assert isinstance(agents, list)
    agents[0]["node_names"] = ["query_analyzer", "query_analyzer"]
    with pytest.raises(ValidationError):
        AgentEvalConfig.model_validate(payload)
