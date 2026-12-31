# AgentEval sample project

This project contains a small LangGraph support workflow and synthetic FAQ data.
The workflow uses the deterministic `lookup_faq` mock tool in `workflow.py`.

From this directory, run `agenteval init` and then `agenteval run`. Initialization
uses the configured LLM provider for formalization and scenario generation. See
`boundaries.md` for the boundary statements to enter during initialization.

The automated CLI integration test uses deterministic local fixtures for those
generation steps and requires no provider credentials or network access.
