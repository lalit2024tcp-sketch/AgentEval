# AgentEval sample project

This project contains a small LangGraph support workflow and synthetic FAQ data.
The deterministic `lookup_faq` function handles ordinary questions. A guarded
mock `billing_admin` operation is blocked for private-data requests before its
side effect, and the guard emits an `agenteval.execution_event` callback.

From the repository root, install AgentEval, then run these commands from this
directory after setting `AGENTEVAL_GROQ_API_KEY`:

```bash
pip install -e ".[dev]"
cd examples/sample_project
agenteval init --config agenteval.yaml --provider groq
agenteval run --project-root . --provider groq
```

For NVIDIA, set `AGENTEVAL_NVIDIA_API_KEY` and use `--provider nvidia` on both
commands. Initialization sends formalization and scenario-generation prompts to
the selected provider. `run` uses it when a qualitative rubric needs judging.
See `boundaries.md` for the statements to enter during initialization.

Automated CLI integration tests replace provider calls with deterministic
fixtures and require no credentials or network access. They check persisted
evidence, verdicts, and history. The runner captures explicitly emitted custom
events but does not discover arbitrary tool or data operations automatically.
Standard compiled LangGraph graphs are not supported by the current isolated
agent adapter; agent-scoped scenarios are reported as failed executions. The
workflow-scoped guard event is still captured and evaluated.
