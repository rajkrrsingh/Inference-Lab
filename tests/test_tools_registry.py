"""Registry behaviour, tested with a throwaway tool so it is independent of the real ones."""

import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from inference_lab.tools.errors import NotFoundError
from inference_lab.tools.registry import Tool, ToolRegistry, ToolResult


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="Text to echo", max_length=20)


class EchoOut(BaseModel):
    echoed: str


def _echo(args: EchoArgs) -> ToolResult:
    if args.text == "missing":
        raise NotFoundError("nothing here")
    if args.text == "boom":
        raise RuntimeError("SENSITIVE internal detail")
    return ToolResult(data=EchoOut(echoed=args.text), summary=f"echoed {args.text}")


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool("echo", "Echo text back.", EchoArgs, _echo))
    return reg


def _content(outcome_content: str) -> dict[str, Any]:
    parsed = json.loads(outcome_content)
    assert isinstance(parsed, dict)
    return parsed


def test_happy_path(registry: ToolRegistry) -> None:
    outcome = registry.dispatch("echo", '{"text": "hi"}')
    assert outcome.ok
    assert outcome.name == "echo"
    assert outcome.summary == "echoed hi"
    assert _content(outcome.content) == {"echoed": "hi"}


def test_schema_is_openai_shaped_and_lean(registry: ToolRegistry) -> None:
    (schema,) = registry.schemas()
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "echo"
    assert fn["description"] == "Echo text back."
    assert fn["parameters"]["required"] == ["text"]
    assert "title" not in json.dumps(fn["parameters"]), "titles waste a 4096-token context"


def test_duplicate_registration_rejected(registry: ToolRegistry) -> None:
    with pytest.raises(ValueError, match="already registered"):
        registry.register(Tool("echo", "again", EchoArgs, _echo))


def test_unknown_tool(registry: ToolRegistry) -> None:
    outcome = registry.dispatch("rm_rf", "{}")
    assert not outcome.ok
    assert _content(outcome.content)["error"] == "unknown_tool"
    assert "echo" in _content(outcome.content)["message"]


@pytest.mark.parametrize(
    "raw",
    ["{not json", "[]", '"str"', "42", '{"text": 5}', "{}", '{"text": "x", "extra": 1}'],
)
def test_bad_arguments_never_raise(registry: ToolRegistry, raw: str) -> None:
    outcome = registry.dispatch("echo", raw)
    assert not outcome.ok
    assert _content(outcome.content)["error"] == "invalid_arguments"


def test_oversized_arguments_rejected(registry: ToolRegistry) -> None:
    outcome = registry.dispatch("echo", '{"text": "' + "a" * 5000 + '"}')
    assert _content(outcome.content)["error"] == "invalid_arguments"


def test_validation_error_does_not_echo_input(registry: ToolRegistry) -> None:
    outcome = registry.dispatch("echo", '{"text": "' + "ECHOED_INPUT" * 5 + '"}')
    assert not outcome.ok
    assert "ECHOED_INPUT" not in outcome.content


def test_domain_error_becomes_payload(registry: ToolRegistry) -> None:
    outcome = registry.dispatch("echo", '{"text": "missing"}')
    assert not outcome.ok
    assert _content(outcome.content) == {"error": "not_found", "message": "nothing here"}


def test_unexpected_crash_is_generic_and_leaks_nothing(registry: ToolRegistry) -> None:
    outcome = registry.dispatch("echo", '{"text": "boom"}')
    assert not outcome.ok
    assert _content(outcome.content)["error"] == "internal_error"
    assert "SENSITIVE" not in outcome.content
    assert "SENSITIVE" not in outcome.summary
