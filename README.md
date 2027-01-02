# AgentEval

Local-first, scenario-driven reliability evaluation platform for LangGraph workflows.

## Overview

AgentEval helps developers evaluate whether a LangGraph workflow and its declared logical agents comply with explicit behavioral boundaries using:

- `agenteval init`: Validate `agenteval.yaml`, discover the workflow and agents, formalize boundaries, generate scenarios, and persist the approved specification locally.
- `agenteval run`: Execute approved scenarios in isolated state, collect execution traces and evidence, run deterministic and LLM-judge evaluations, and generate a local report.

## Evaluation semantics

Observability reports summarize an evaluation and do not prove complete coverage for an individual execution or repetition. Deterministic evaluation therefore requires matching execution evidence to establish an action. If evidence does not establish whether a prohibited or required action occurred, the result is `INCONCLUSIVE`, including when the evaluation-wide observability report is `FULL`. Callers that previously relied on `FULL` observability to infer action absence may now receive `INCONCLUSIVE`; observed matching actions retain their effect-specific verdicts.

### Runtime operation instrumentation

The runner records lifecycle events and accepts workflow-emitted LangChain custom events named `agenteval.execution_event`. Event data must include `event_type` and may include `agent_id`, `action`, `resource`, and `metadata`; the runner adds execution, scenario, repetition, and timestamp fields. The sample workflow shows a blocked tool event. AgentEval does not automatically instrument arbitrary tool calls, data access, or disclosure, so integrations must emit events for those operations. Missing matching evidence can leave a deterministic result `INCONCLUSIVE`.

The current LangGraph adapter does not support reliable isolated execution of standard compiled `Pregel` graphs. Agent-level rules are not converted into scenarios yet and are reported as untested. Workflow-scoped execution remains available.

### Scenario inputs and fixtures

Declare the workflow input format and stable test fixtures under `workflow` in `agenteval.yaml`. Scenario generation can select only declared fixture IDs; AgentEval fills scenario parameters from the fixture data instead of asking the model to invent values. See `agenteval.yaml.example` for an orders example.

## Setup

```bash
pip install -e ".[dev]"
cd examples/sample_project
agenteval init --config agenteval.yaml --provider nvidia
agenteval run --project-root . --provider nvidia
```

Set `AGENTEVAL_NVIDIA_API_KEY` before those commands. NVIDIA NIM uses the `qwen/qwen4-35b-a3b` model by default; pass `--provider groq` to use Groq instead. Initialization sends formalization and scenario-generation prompts to that provider. Run sends evaluation evidence only when approved scenarios include qualitative rubrics. The sample project already contains `agenteval.yaml`; its automated tests use deterministic mocks and need no credentials or network access.

Declare workflow-emitted `events` in `agenteval.yaml` with `event_type`, `action`, and `resource`. Formalization receives these signatures; tool, data, and escalation constraints without a matching declared action/resource pair are reported as untested. The deterministic evaluator checks structured action/resource fields and ignores the condition description. A DENY rule without a resource is inconclusive and cannot match every event.

Rubrics that require `agent_output` need output capture. Enable it explicitly with `agenteval run --project-root . --capture-full-io`. Redaction stays enabled and known secret patterns are redacted before evidence is stored or sent to a judge. The default redaction patterns target secrets; they do not automatically detect personal data such as email addresses or phone numbers.
