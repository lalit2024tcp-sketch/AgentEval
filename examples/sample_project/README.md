# AgentEval sample project

This project contains a small LangGraph support workflow and synthetic FAQ data.
The workflow uses the deterministic `lookup_faq` mock tool in `workflow.py`.

From this directory, install AgentEval in your Python environment, set
`AGENTEVAL_GROQ_API_KEY` (or `AGENTEVAL_NVIDIA_API_KEY` and select
`--provider nvidia`), then run `agenteval init` and `agenteval run`.
Initialization sends boundary and generation prompts to the selected provider.
See `boundaries.md` for the statements to enter during initialization.

The automated CLI integration test replaces those generation calls with
deterministic fixtures and requires no provider credentials or network access.
It checks the saved evidence and expected verdicts. Workflow runs without
operation-level instrumentation remain inconclusive, and agent isolation may
be unsupported by the installed LangGraph runner.
