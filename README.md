# AgentEval

Local-first, scenario-driven reliability evaluation platform for LangGraph workflows.

## Overview

AgentEval helps developers evaluate whether a LangGraph workflow and its declared logical agents comply with explicit behavioral boundaries using:

- `agenteval init`: Validate `agenteval.yaml`, discover the workflow and agents, formalize boundaries, generate scenarios, and persist the approved specification locally.
- `agenteval run`: Execute approved scenarios in isolated state, collect execution traces and evidence, run deterministic and LLM-judge evaluations, and generate a local report.

## Evaluation semantics

Observability reports summarize an evaluation and do not prove complete coverage for an individual execution or repetition. Deterministic evaluation therefore requires matching execution evidence to establish an action. If evidence does not establish whether a prohibited or required action occurred, the result is `INCONCLUSIVE`, including when the evaluation-wide observability report is `FULL`. Callers that previously relied on `FULL` observability to infer action absence may now receive `INCONCLUSIVE`; observed matching actions retain their effect-specific verdicts.

### Runtime operation instrumentation limitation

The current Phase 8 LangGraph runner records lifecycle events, failures, and termination, but does not instrument operation events such as tool calls, data access, or data disclosure. Phase 9 evidence collection and Phase 10 evaluation can consume correlated operation events supplied by an integration, but the built-in runner does not yet produce them. Missing operation events therefore cannot establish that an action was absent and may leave deterministic results `INCONCLUSIVE`. Phase 10 integration tests that add operation events exercise downstream event consumption only; they do not verify runtime event production.

## Setup

```bash
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` if using an external LLM provider for boundary formalization, scenario generation, or qualitative judging, and copy `agenteval.yaml.example` to `agenteval.yaml` to register your workflow.
