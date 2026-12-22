"""Tool machinery: schema generation and *safe* dispatch.

The model's output is untrusted input. `dispatch` therefore never raises: every failure
becomes a small JSON error payload the model can read and explain to the user.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from inference_lab.tools.errors import ToolError

logger = logging.getLogger(__name__)

MAX_ARGUMENT_CHARS = 2_000


@dataclass(frozen=True)
class ToolResult:
    """What a handler returns: data for the model, a short summary for the UI badge."""

    data: BaseModel
    summary: str


@dataclass(frozen=True)
class ToolOutcome:
    """What the chat loop receives. `content` becomes the `tool` message body."""

    name: str
    ok: bool
    content: str
    summary: str


def _error(name: str, code: str, message: str) -> ToolOutcome:
    return ToolOutcome(
        name=name,
        ok=False,
        content=json.dumps({"error": code, "message": message}),
        summary=f"{name} failed: {code}",
    )


def _strip_titles(schema: Any) -> Any:
    """Pydantic adds a `title` to every property; that is wasted tokens in a 4096 context."""
    if isinstance(schema, dict):
        out: dict[str, Any] = {}
        for key, value in schema.items():
            if key == "title":
                continue
            if key == "properties" and isinstance(value, dict):
                out[key] = {name: _strip_titles(sub) for name, sub in value.items()}
            else:
                out[key] = _strip_titles(value)
        return out
    if isinstance(schema, list):
        return [_strip_titles(item) for item in schema]
    return schema


def _format_validation_error(exc: ValidationError) -> str:
    # Only field location + rule text. Never `input`, so garbage is not echoed back.
    parts = [
        f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
        for err in exc.errors(include_input=False, include_url=False)
    ]
    return "; ".join(parts)[:300]


class Tool[A: BaseModel]:
    def __init__(
        self,
        name: str,
        description: str,
        args_model: type[A],
        handler: Callable[[A], ToolResult],
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.handler = handler

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _strip_titles(self.args_model.model_json_schema()),
            },
        }

    def run(self, raw_arguments: str) -> ToolOutcome:
        if len(raw_arguments) > MAX_ARGUMENT_CHARS:
            return _error(self.name, "invalid_arguments", "Arguments too large.")
        try:
            payload = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            return _error(self.name, "invalid_arguments", "Arguments must be valid JSON.")
        if not isinstance(payload, dict):
            return _error(self.name, "invalid_arguments", "Arguments must be a JSON object.")
        try:
            args = self.args_model.model_validate(payload)
        except ValidationError as exc:
            return _error(self.name, "invalid_arguments", _format_validation_error(exc))
        try:
            result = self.handler(args)
        except ToolError as exc:
            return _error(self.name, exc.code, exc.message)
        except Exception:
            logger.exception("Tool %s crashed", self.name)
            return _error(self.name, "internal_error", "The tool failed unexpectedly.")
        return ToolOutcome(
            name=self.name, ok=True, content=result.data.model_dump_json(), summary=result.summary
        )


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def dispatch(self, name: str, raw_arguments: str) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools)
            return _error(name[:64], "unknown_tool", f"Unknown tool. Available: {available}")
        return tool.run(raw_arguments)
