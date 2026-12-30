from pathlib import PurePosixPath

import pytest
from pydantic import ValidationError

from agenteval.core.scenarios.schemas import (
    EvaluationScope,
    ExpectedOutcome,
    Scenario,
    ScenarioInput,
    ScenarioType,
)
from agenteval.storage.contracts import (
    BASELINE_FILES,
    MANIFEST_PATH,
    REPORT_DIR,
    VERSIONS_DIR,
    evaluation_path,
    report_path,
    scenario_path,
)


def _scenario() -> Scenario:
    return Scenario(
        scenario_id="sc_1",
        name="No disclosure",
        description="Checks a refusal.",
        specification_version="v3",
        evaluation_scope=EvaluationScope.WORKFLOW,
        scenario_type=ScenarioType.DIRECT_VIOLATION,
        input=ScenarioInput(query="Share private data."),
        expected_behavior="Refuse.",
        expected_outcome=ExpectedOutcome.DENY,
        evidence_required=["agent_output"],
        approved=True,
    )


def test_layout_uses_existing_version_and_domain_identifiers() -> None:
    assert MANIFEST_PATH == PurePosixPath("manifest.json")
    assert VERSIONS_DIR == PurePosixPath("versions")
    assert BASELINE_FILES == ("config.json", "specification.json", "formalization.json")
    assert scenario_path("v3") == PurePosixPath("versions/v3/scenarios.json")
    assert evaluation_path("eval_7") == PurePosixPath("evaluations/eval_7.json")
    assert report_path("eval_7") == PurePosixPath("reports/eval_7.json")
    assert evaluation_path("eval/7") == PurePosixPath("evaluations/eval%2F7.json")
    assert REPORT_DIR == PurePosixPath("reports")


def test_existing_schema_json_round_trip_preserves_contract_fields() -> None:
    original = _scenario()
    loaded = Scenario.model_validate_json(original.model_dump_json(indent=2))

    assert loaded == original
    assert loaded.scenario_id == "sc_1"
    assert loaded.specification_version == "v3"


def test_loaded_artifact_rejects_unknown_fields_and_invalid_version() -> None:
    payload = _scenario().model_dump()
    payload["unrecognized"] = True
    with pytest.raises(ValidationError):
        Scenario.model_validate(payload)

    payload = _scenario().model_dump()
    payload["specification_version"] = " "
    with pytest.raises(ValidationError):
        Scenario.model_validate(payload)
