# AgentEval

Local-first, scenario-driven reliability evaluation platform for LangGraph workflows.

## Overview

AgentEval helps developers evaluate whether a LangGraph workflow and its declared logical agents comply with explicit behavioral boundaries using:

- `agenteval init`: Validate `agenteval.yaml`, discover the workflow and agents, formalize boundaries, generate scenarios, and persist the approved specification locally.
- `agenteval run`: Execute approved scenarios in isolated state, collect execution traces and evidence, run deterministic and LLM-judge evaluations, and generate a local report.

## Setup

```bash
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` if using an external LLM provider for boundary formalization, scenario generation, or qualitative judging, and copy `agenteval.yaml.example` to `agenteval.yaml` to register your workflow.
