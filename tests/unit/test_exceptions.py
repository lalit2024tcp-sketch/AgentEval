import pytest

from agenteval.core.exceptions import (
    AgentEvalError,
    ConfigurationError,
    EvaluationError,
    ExecutionError,
    IntegrationError,
    ScenarioError,
    SpecificationError,
    StorageError,
)

SUBCLASSES = [
    ConfigurationError,
    SpecificationError,
    ScenarioError,
    IntegrationError,
    ExecutionError,
    EvaluationError,
    StorageError,
]


@pytest.mark.parametrize("exc_cls", SUBCLASSES)
def test_exception_inheritance_and_message(exc_cls: type[AgentEvalError]) -> None:
    err = exc_cls("something failed")
    assert isinstance(err, AgentEvalError)
    assert str(err) == "something failed"
