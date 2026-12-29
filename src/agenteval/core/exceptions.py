class AgentEvalError(Exception):
    """Base exception for all AgentEval errors."""


class ConfigurationError(AgentEvalError):
    """Raised when configuration loading or validation fails."""


class SpecificationError(AgentEvalError):
    """Raised when specification validation, formalization, or versioning fails."""


class ScenarioError(AgentEvalError):
    """Raised when scenario generation or validation fails."""


class IntegrationError(AgentEvalError):
    """Raised when workflow loading, graph inspection, node mapping, or external LLM/service integration fails."""


class ExecutionError(AgentEvalError):
    """Raised when workflow or agent execution fails."""


class EvaluationError(AgentEvalError):
    """Raised when evaluation, judging, or evidence collection fails."""


class StorageError(AgentEvalError):
    """Raised when local storage operations fail."""
