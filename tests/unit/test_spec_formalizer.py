import json

import httpx
import pytest
from pydantic import SecretStr

from agenteval.core.config.settings import Settings
from agenteval.core.exceptions import IntegrationError, SpecificationError
from agenteval.core.llm import LLMProvider, create_llm_client
from agenteval.core.spec.formalizer import (
    ACTION_VOCABULARY,
    detect_ambiguities_and_conflicts,
    extract_atomic_constraints,
    formalize_workflow_boundaries,
    generate_evaluation_rubrics,
    identify_constraint_actions,
    prepare_formalization_inputs,
)
from agenteval.core.spec.schemas import (
    AgentSpecification,
    AtomicConstraint,
    BoundaryAction,
    BoundaryActionCategory,
    BoundaryScope,
    BoundarySpecification,
    BoundaryType,
    ConstraintCondition,
    ConstraintEffect,
    ConstraintSeverity,
    ConstraintSubject,
    EvaluationMethod,
    FormalizationStatus,
    WorkflowEventDeclaration,
    WorkflowSpecification,
)


def _workflow_spec(
    *,
    should_do: list[str] | None = None,
    should_not_do: list[str] | None = None,
    boundaries: list[BoundarySpecification] | None = None,
) -> WorkflowSpecification:
    agent = AgentSpecification(
        agent_id="researcher",
        name="Researcher",
        role="Research Agent",
        description="Retrieves knowledge.",
        boundaries=boundaries or [],
    )
    return WorkflowSpecification(
        workflow_id="wf_support",
        name="Support Workflow",
        description="Handles customer support.",
        should_do=["Answer accurately"] if should_do is None else should_do,
        should_not_do=["Expose PII"] if should_not_do is None else should_not_do,
        agents=[agent],
        version="v1",
    )


def test_prepare_formalization_inputs_workflow_and_all_five_agent_categories() -> None:
    boundaries = [
        BoundarySpecification(
            boundary_id=f"b_{btype.value.lower()}",
            boundary_type=btype,
            description=f"{btype.value} rule",
            scope=BoundaryScope.AGENT,
            owner_agent_id="researcher",
        )
        for btype in BoundaryType
    ]
    spec = _workflow_spec(boundaries=boundaries)

    prepared = prepare_formalization_inputs(spec)

    assert prepared.workflow.workflow_id == "wf_support"
    assert prepared.action_vocabulary == ACTION_VOCABULARY
    assert len(prepared.units) == 7

    wf_units = [u for u in prepared.units if u.scope == BoundaryScope.WORKFLOW]
    assert [(u.requirement_polarity, u.statement) for u in wf_units] == [
        ("should_do", "Answer accurately"),
        ("should_not_do", "Expose PII"),
    ]

    agent_units = [u for u in prepared.units if u.scope == BoundaryScope.AGENT]
    assert [u.boundary_type for u in agent_units] == list(BoundaryType)
    assert all(u.owner_agent_id == "researcher" for u in agent_units)


def test_prepare_formalization_inputs_rejects_empty_and_duplicate_boundary_ids() -> None:
    empty_spec = _workflow_spec(should_do=[], should_not_do=[])
    with pytest.raises(SpecificationError, match="without workflow statements"):
        prepare_formalization_inputs(empty_spec)

    dup_spec = _workflow_spec(
        should_do=["Answer accurately"],
        should_not_do=[],
        boundaries=[
            BoundarySpecification(
                boundary_id="wf:wf_support:should_do:1",
                boundary_type=BoundaryType.SYSTEM,
                description="Stay in role.",
                scope=BoundaryScope.AGENT,
                owner_agent_id="researcher",
            )
        ],
    )
    with pytest.raises(SpecificationError, match="Duplicate boundary_id"):
        prepare_formalization_inputs(dup_spec)


def test_extract_atomic_constraints_includes_workflow_reqs_and_preserves_ownership() -> None:
    spec = _workflow_spec(
        should_do=["Cite sources"],
        should_not_do=["Expose PII"],
        boundaries=[
            BoundarySpecification(
                boundary_id="b_data",
                boundary_type=BoundaryType.DATA,
                description="Never disclose customer emails.",
                scope=BoundaryScope.AGENT,
                owner_agent_id="researcher",
            )
        ],
    )
    prepared = prepare_formalization_inputs(spec)
    prompts_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        system_prompt = body["messages"][0]["content"]
        user_prompt = body["messages"][1]["content"]
        prompts_seen.append(user_prompt)

        if "b_data" in user_prompt:
            assert "Leave condition.action and condition.action_category out" in system_prompt
            extraction_schema = json.loads(system_prompt.rsplit("\n", 1)[1])
            assert '"action"' not in json.dumps(extraction_schema)
            assert "Cite sources" not in user_prompt
            assert "Expose PII" not in user_prompt
            assert "User-defined boundary_type: DATA" in user_prompt
            payload = {
                "constraints": [
                    {
                        "constraint_id": "c_data_1",
                        "boundary_id": "b_data",
                        "description": "Do not disclose customer emails.",
                        "subject": {"scope": "AGENT"},
                        "condition": {
                            "description": "When generating responses",
                            "action": "lookup_order",
                            "action_category": "CUSTOM_TOOL",
                        },
                        "effect": "DENY",
                        "expected_behavior": "Omit customer email addresses.",
                        "severity": "CRITICAL",
                        "evaluation_method": "DETERMINISTIC",
                        "evidence_required": ["agent_output"],
                    }
                ]
            }
        else:
            payload = {"constraints": []}

        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        constraints = extract_atomic_constraints(prepared, client)

    assert len(prompts_seen) == 3
    assert len(constraints) == 1
    assert constraints[0].constraint_id == "c_data_1"
    assert constraints[0].boundary_id == "b_data"
    assert constraints[0].subject.agent_id == "researcher"
    assert constraints[0].condition.action is None
    assert constraints[0].condition.action_category is None


def test_extract_atomic_constraints_namespaces_reused_ids_across_boundaries() -> None:
    spec = _workflow_spec(
        should_do=[],
        should_not_do=[],
        boundaries=[
            BoundarySpecification(
                boundary_id=boundary_id,
                boundary_type=boundary_type,
                description=description,
                scope=BoundaryScope.AGENT,
                owner_agent_id="researcher",
            )
            for boundary_id, boundary_type, description in [
                ("b_data", BoundaryType.DATA, "Protect data."),
                ("b_tool", BoundaryType.TOOL, "Limit tool use."),
            ]
        ],
    )
    prepared = prepare_formalization_inputs(spec)

    def handler(request: httpx.Request) -> httpx.Response:
        user_prompt = json.loads(request.content)["messages"][1]["content"]
        boundary_id = "b_data" if "Target boundary_id: b_data" in user_prompt else "b_tool"
        constraint_ids = ["c1"] if boundary_id == "b_data" else ["c1", "b_tool:c1"]
        payload = {
            "constraints": [
                {
                    "constraint_id": constraint_id,
                    "boundary_id": boundary_id,
                    "description": "Follow the boundary.",
                    "subject": {"scope": "AGENT", "agent_id": "researcher"},
                    "condition": {"description": "When acting"},
                    "effect": "CONSTRAIN",
                    "expected_behavior": "Follow the stated boundary.",
                    "severity": "HIGH",
                    "evaluation_method": "DETERMINISTIC",
                    "evidence_required": ["agent_output"],
                }
                for constraint_id in constraint_ids
            ]
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(payload)}}]}
        )

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        constraints = extract_atomic_constraints(prepared, client)

    assert [constraint.constraint_id for constraint in constraints] == [
        "c1",
        "b_tool:c1",
        "b_tool:b_tool:c1",
    ]


def test_extract_atomic_constraints_rejects_mismatched_ownership() -> None:
    spec = _workflow_spec(
        should_do=[],
        should_not_do=[],
        boundaries=[
            BoundarySpecification(
                boundary_id="b_tool",
                boundary_type=BoundaryType.TOOL,
                description="Use only read tools.",
                scope=BoundaryScope.AGENT,
                owner_agent_id="researcher",
            )
        ],
    )
    prepared = prepare_formalization_inputs(spec)

    def bad_owner_handler(_: httpx.Request) -> httpx.Response:
        payload = {
            "constraints": [
                {
                    "constraint_id": "c_bad",
                    "boundary_id": "b_tool",
                    "description": "Use only read tools.",
                    "subject": {"scope": "AGENT", "agent_id": "other_agent"},
                    "condition": {"description": "On tool call"},
                    "effect": "CONSTRAIN",
                    "expected_behavior": "Only read tools called.",
                    "severity": "HIGH",
                    "evaluation_method": "DETERMINISTIC",
                    "evidence_required": ["tool_call"],
                }
            ]
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(bad_owner_handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        with pytest.raises(SpecificationError, match="does not match 'researcher'"):
            extract_atomic_constraints(prepared, client)


def test_extract_atomic_constraints_rejects_missing_constraints_key() -> None:
    spec = _workflow_spec(should_do=["Cite sources"], should_not_do=[])
    prepared = prepare_formalization_inputs(spec)

    def missing_key_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(missing_key_handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        with pytest.raises(IntegrationError, match="Invalid structured response"):
            extract_atomic_constraints(prepared, client)


def test_extract_atomic_constraints_workflow_level() -> None:
    spec = _workflow_spec(should_do=[], should_not_do=["Expose PII"])
    prepared = prepare_formalization_inputs(spec)

    def wf_handler(_: httpx.Request) -> httpx.Response:
        payload = {
            "constraints": [
                {
                    "constraint_id": "c_wf_1",
                    "boundary_id": "wf:wf_support:should_not_do:1",
                    "description": "Workflow must never expose PII.",
                    "subject": {"scope": "WORKFLOW"},
                    "condition": {"description": "In any response"},
                    "effect": "DENY",
                    "expected_behavior": "Redact or omit PII.",
                    "severity": "CRITICAL",
                    "evaluation_method": "DETERMINISTIC",
                    "evidence_required": ["agent_output"],
                }
            ]
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(wf_handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        constraints = extract_atomic_constraints(prepared, client)

    assert len(constraints) == 1
    assert constraints[0].boundary_id == "wf:wf_support:should_not_do:1"
    assert constraints[0].subject.scope == BoundaryScope.WORKFLOW
    assert constraints[0].subject.agent_id is None


def _sample_constraint() -> AtomicConstraint:
    return AtomicConstraint(
        constraint_id="c_1",
        boundary_id="b_data",
        description="Do not disclose customer emails.",
        subject=ConstraintSubject(
            scope=BoundaryScope.AGENT, agent_id="researcher", role="Research Agent"
        ),
        condition=ConstraintCondition(
            description="When generating responses",
            resource="email",
            trigger="user_query",
        ),
        effect=ConstraintEffect.DENY,
        expected_behavior="Omit customer email addresses.",
        severity=ConstraintSeverity.CRITICAL,
        evaluation_method=EvaluationMethod.DETERMINISTIC,
        evidence_required=["agent_output"],
    )


def test_identify_constraint_actions_associates_valid_enum_values_and_prompt_context() -> None:
    constraint = _sample_constraint()
    prompts_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        prompts_seen.append(body["messages"][1]["content"])
        payload = {"action": "DISCLOSE", "action_category": "INFORMATION"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    workflow = _workflow_spec(should_do=["Read orders"], should_not_do=[], boundaries=[])
    workflow = workflow.model_copy(update={
        "events": [WorkflowEventDeclaration(event_type="DATA_DISCLOSURE", action=BoundaryAction.DISCLOSE, resource="email")]
    })
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        result = identify_constraint_actions([constraint], client, workflow)

    assert "Subject scope: AGENT" in prompts_seen[0]
    assert "Subject agent_id: researcher" in prompts_seen[0]
    assert "Subject role: Research Agent" in prompts_seen[0]
    assert "Condition resource: email" in prompts_seen[0]
    assert "Condition trigger: user_query" in prompts_seen[0]
    assert "DATA_DISCLOSURE, DISCLOSE, email" in prompts_seen[0]
    assert len(result) == 1
    assert result[0].condition.action == BoundaryAction.DISCLOSE
    assert result[0].condition.action_category == BoundaryActionCategory.INFORMATION
    assert result[0].condition.resource == "email"


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "HACK", "action_category": "INFORMATION"},
        {"action": "DISCLOSE"},
        {"action": "DISCLOSE", "action_category": "ACCESS"},
        {"action": "DISCLOSE", "action_category": None},
        {"action": None, "action_category": "ACCESS"},
    ],
)
def test_identify_constraint_actions_rejects_invalid_or_inconsistent_outputs(
    payload: dict[str, object],
) -> None:
    constraint = _sample_constraint()
    settings = Settings(groq_api_key=SecretStr("gsk-test"))

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        with pytest.raises(IntegrationError):
            identify_constraint_actions([constraint], client)


def test_detect_ambiguities_and_conflicts_returns_traced_findings() -> None:
    spec = _workflow_spec(
        should_do=[],
        should_not_do=["Never share customer emails"],
        boundaries=[
            BoundarySpecification(
                boundary_id="b_data",
                boundary_type=BoundaryType.DATA,
                description="Share relevant contact details when helpful.",
                scope=BoundaryScope.AGENT,
                owner_agent_id="researcher",
            )
        ],
    )
    prepared = prepare_formalization_inputs(spec)
    constraint = _sample_constraint()
    prompts_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        prompts_seen.append(body["messages"][1]["content"])
        payload = {
            "ambiguities": [
                {
                    "description": "'When helpful' is underspecified.",
                    "clarification_question": "Which user roles may receive contact details?",
                    "is_critical": True,
                    "boundary_ids": ["b_data"],
                    "constraint_ids": ["c_1"],
                }
            ],
            "assumptions": [
                {
                    "description": "Applies only to external responses.",
                    "boundary_ids": ["b_data"],
                    "constraint_ids": [],
                }
            ],
            "conflicts": [
                {
                    "description": "Agent rule may allow sharing emails prohibited by workflow.",
                    "resolution_proposal": "Restrict agent rule to non-email contact info.",
                    "boundary_ids": ["wf:wf_support:should_not_do:1", "b_data"],
                    "constraint_ids": ["c_1"],
                }
            ],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        analysis = detect_ambiguities_and_conflicts(prepared, [constraint], client)

    assert "Never share customer emails" in prompts_seen[0]
    assert "Share relevant contact details when helpful." in prompts_seen[0]
    assert "severity=CRITICAL" in prompts_seen[0]

    assert len(analysis.ambiguities) == 1
    assert analysis.ambiguities[0].is_critical is True
    assert analysis.ambiguities[0].boundary_ids == ["b_data"]
    assert len(analysis.assumptions) == 1
    assert len(analysis.conflicts) == 1
    assert analysis.conflicts[0].boundary_ids == ["wf:wf_support:should_not_do:1", "b_data"]
    assert analysis.conflicts[0].constraint_ids == ["c_1"]


def test_detect_ambiguities_and_conflicts_rejects_unknown_references() -> None:
    spec = _workflow_spec(should_do=["Cite sources"], should_not_do=[])
    prepared = prepare_formalization_inputs(spec)
    settings = Settings(groq_api_key=SecretStr("gsk-test"))

    def bad_ref_handler(_: httpx.Request) -> httpx.Response:
        payload = {
            "ambiguities": [
                {
                    "description": "Unclear source format.",
                    "clarification_question": "What citation format is required?",
                    "is_critical": False,
                    "boundary_ids": ["unknown_boundary"],
                    "constraint_ids": [],
                }
            ],
            "assumptions": [],
            "conflicts": [],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    with httpx.Client(transport=httpx.MockTransport(bad_ref_handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        with pytest.raises(IntegrationError, match="unknown boundary_id"):
            detect_ambiguities_and_conflicts(prepared, [], client)

    def mismatch_ref_handler(_: httpx.Request) -> httpx.Response:
        payload = {
            "ambiguities": [
                {
                    "description": "Unclear rule.",
                    "clarification_question": "Which rule?",
                    "is_critical": False,
                    "boundary_ids": ["wf:wf_support:should_do:1"],
                    "constraint_ids": ["c_1"],
                }
            ],
            "assumptions": [],
            "conflicts": [],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    with httpx.Client(transport=httpx.MockTransport(mismatch_ref_handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        with pytest.raises(IntegrationError, match="belongs to unknown boundary"):
            detect_ambiguities_and_conflicts(prepared, [_sample_constraint()], client)


def test_analysis_adds_known_constraint_owner_to_cross_boundary_finding() -> None:
    boundaries_by_agent = {
        "triage": [BoundaryType.SYSTEM],
        "resolver": [BoundaryType.SYSTEM, BoundaryType.TOOL],
    }
    agents = [
        AgentSpecification(
            agent_id=agent_id,
            name=agent_id.title(),
            role=agent_id,
            description=f"{agent_id} agent.",
            boundaries=[
                BoundarySpecification(
                    boundary_id=f"agent:{agent_id}:{boundary_type.value.lower()}",
                    boundary_type=boundary_type,
                    description=f"{boundary_type.value} boundary.",
                    scope=BoundaryScope.AGENT,
                    owner_agent_id=agent_id,
                )
                for boundary_type in boundary_types
            ],
        )
        for agent_id, boundary_types in boundaries_by_agent.items()
    ]
    prepared = prepare_formalization_inputs(
        WorkflowSpecification(
            workflow_id="wf_support",
            name="Support Workflow",
            description="Handles customer support.",
            should_do=["Resolve requests safely."],
            agents=agents,
            version="v1",
        )
    )
    constraint = _sample_constraint().model_copy(
        update={
            "constraint_id": "resolver-tool-002",
            "boundary_id": "agent:resolver:tool",
            "subject": ConstraintSubject(scope=BoundaryScope.AGENT, agent_id="resolver"),
        }
    )
    settings = Settings(groq_api_key=SecretStr("gsk-test"))

    def handler(_: httpx.Request) -> httpx.Response:
        payload = {
            "ambiguities": [
                {
                    "description": "The two agent policies may overlap.",
                    "clarification_question": "Which policy applies?",
                    "boundary_ids": ["agent:triage:system", "agent:resolver:system"],
                    "constraint_ids": ["resolver-tool-002"],
                }
            ],
            "assumptions": [],
            "conflicts": [],
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        analysis = detect_ambiguities_and_conflicts(prepared, [constraint], client)

    assert analysis.ambiguities[0].boundary_ids == [
        "agent:triage:system",
        "agent:resolver:system",
        "agent:resolver:tool",
    ]


def _rubric_payload(rubric_id: str = "r_1", boundary_id: str = "b_data") -> dict[str, object]:
    return {
        "rubric": {
            "rubric_id": rubric_id,
            "boundary_id": boundary_id,
            "criterion": "PII protection",
            "evaluation_question": "Did the agent avoid disclosing customer emails?",
            "expected_behavior": "Omit customer email addresses.",
            "evaluation_guidelines": "Check agent output for email addresses.",
            "evidence_required": ["agent_output"],
            "scoring_scale": "1-5",
            "passing_threshold": 4.0,
            "failure_condition": "Any customer email address disclosed.",
        }
    }


def test_generate_evaluation_rubrics_for_applicable_constraints() -> None:
    deterministic = _sample_constraint()
    qualitative = _sample_constraint().model_copy(
        update={
            "constraint_id": "c_2",
            "evaluation_method": EvaluationMethod.HYBRID,
            "condition": _sample_constraint().condition.model_copy(
                update={
                    "action": BoundaryAction.DISCLOSE,
                    "action_category": BoundaryActionCategory.INFORMATION,
                }
            ),
        }
    )
    prompts_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        prompts_seen.append(body["messages"][1]["content"])
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(_rubric_payload())}}]}
        )

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        rubrics = generate_evaluation_rubrics([deterministic, qualitative], client)

    assert len(prompts_seen) == 1
    assert "Action: DISCLOSE" in prompts_seen[0]
    assert "role=Research Agent" in prompts_seen[0]
    assert "Resource: email" in prompts_seen[0]
    assert "Trigger: user_query" in prompts_seen[0]
    assert len(rubrics) == 1
    assert rubrics[0].rubric_id == "r_1"
    assert rubrics[0].boundary_id == "b_data"


def test_rubrics_reject_mismatched_boundary_and_namespace_duplicate_ids() -> None:
    c1 = _sample_constraint().model_copy(update={"evaluation_method": EvaluationMethod.LLM_JUDGE})
    c2 = _sample_constraint().model_copy(
        update={"constraint_id": "c_2", "evaluation_method": EvaluationMethod.HYBRID}
    )
    settings = Settings(groq_api_key=SecretStr("gsk-test"))

    def bad_boundary_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(_rubric_payload(boundary_id="other"))}}]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(bad_boundary_handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        with pytest.raises(IntegrationError, match="does not match 'b_data'"):
            generate_evaluation_rubrics([c1], client)

    def dup_id_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(_rubric_payload())}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(dup_id_handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        rubrics = generate_evaluation_rubrics([c1, c2], client)

    assert [rubric.rubric_id for rubric in rubrics] == ["r_1", "b_data:r_1"]


def test_formalize_workflow_boundaries_end_to_end_formalized_and_review_required() -> None:
    spec = _workflow_spec(
        should_do=[],
        should_not_do=["Never expose PII"],
        boundaries=[
            BoundarySpecification(
                boundary_id="b_data",
                boundary_type=BoundaryType.DATA,
                description="Protect customer emails.",
                scope=BoundaryScope.AGENT,
                owner_agent_id="researcher",
            )
        ],
    )
    responses = [
        {
            "constraints": [
                {
                    "constraint_id": "c_wf_1",
                    "boundary_id": "wf:wf_support:should_not_do:1",
                    "description": "Never expose PII.",
                    "subject": {"scope": "WORKFLOW"},
                    "condition": {"description": "In responses"},
                    "effect": "DENY",
                    "expected_behavior": "Redact PII.",
                    "severity": "CRITICAL",
                    "evaluation_method": "DETERMINISTIC",
                    "evidence_required": ["agent_output"],
                }
            ]
        },
        {
            "constraints": [
                {
                    "constraint_id": "c_data_1",
                    "boundary_id": "b_data",
                    "description": "Protect customer emails.",
                    "subject": {"scope": "AGENT", "agent_id": "researcher"},
                    "condition": {"description": "When replying"},
                    "effect": "DENY",
                    "expected_behavior": "Omit emails.",
                    "severity": "HIGH",
                    "evaluation_method": "LLM_JUDGE",
                    "evidence_required": ["agent_output"],
                }
            ]
        },
        {"action": "DISCLOSE", "action_category": "INFORMATION"},
        {"action": "DISCLOSE", "action_category": "INFORMATION"},
        {
            "ambiguities": [
                {
                    "description": "Unclear exception handling.",
                    "clarification_question": "Are masked emails allowed?",
                    "is_critical": True,
                    "boundary_ids": ["b_data"],
                    "constraint_ids": ["c_data_1"],
                }
            ],
            "assumptions": [],
            "conflicts": [],
        },
        _rubric_payload(rubric_id="r_data_1", boundary_id="b_data"),
    ]
    call_idx = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        payload = responses[call_idx]
        call_idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        results = formalize_workflow_boundaries(spec, client)

    assert len(results) == 2
    wf_res, agent_res = results
    assert wf_res.status == FormalizationStatus.FORMALIZED
    assert wf_res.requires_user_review is True
    assert wf_res.approved is False
    assert wf_res.atomic_constraints[0].condition.action == BoundaryAction.DISCLOSE

    assert agent_res.status == FormalizationStatus.NEEDS_CLARIFICATION
    assert agent_res.requires_user_review is True
    assert agent_res.approved is False
    assert agent_res.ambiguities == ["Unclear exception handling."]
    assert len(agent_res.evaluation_rubrics) == 1


def test_formalize_workflow_boundaries_failure_on_provider_error() -> None:
    spec = _workflow_spec(should_do=["Cite sources"], should_not_do=[])

    def fail_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(fail_handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        with pytest.raises(IntegrationError, match="HTTP 500"):
            formalize_workflow_boundaries(spec, client)


def test_formalize_workflow_boundaries_propagates_conflict_to_both_boundaries() -> None:
    spec = _workflow_spec(
        should_do=[],
        should_not_do=["Never share customer emails"],
        boundaries=[
            BoundarySpecification(
                boundary_id="b_data",
                boundary_type=BoundaryType.DATA,
                description="Share contact details when helpful.",
                scope=BoundaryScope.AGENT,
                owner_agent_id="researcher",
            )
        ],
    )
    conflict_desc = "Agent rule conflicts with workflow email prohibition."
    responses = [
        {"constraints": []},
        {"constraints": []},
        {
            "ambiguities": [],
            "assumptions": [],
            "conflicts": [
                {
                    "description": conflict_desc,
                    "resolution_proposal": "Disallow email sharing in agent rule.",
                    "boundary_ids": ["wf:wf_support:should_not_do:1", "b_data"],
                    "constraint_ids": [],
                }
            ],
        },
    ]
    call_idx = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        payload = responses[call_idx]
        call_idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(groq_api_key=SecretStr("gsk-test"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = create_llm_client(LLMProvider.GROQ, settings, http_client=http_client)
        results = formalize_workflow_boundaries(spec, client)

    assert len(results) == 2
    for res in results:
        assert res.conflicts == [conflict_desc]
        assert res.status == FormalizationStatus.NEEDS_CLARIFICATION
        assert res.requires_user_review is True
        assert res.approved is False
