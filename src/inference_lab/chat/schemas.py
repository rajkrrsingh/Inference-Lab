"""Request schemas. Strict (`extra="forbid"`) and size-capped: the browser is untrusted."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from inference_lab.chat.personas import PERSONAS

MAX_MESSAGES = 60
MAX_CONTENT_CHARS = 6000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCallFunction(_Strict):
    name: str = Field(max_length=64)
    arguments: str = Field(max_length=2000)


class ToolCall(_Strict):
    id: str = Field(max_length=64)
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(_Strict):
    role: Literal["user", "assistant", "tool"]
    content: str | None = Field(default=None, max_length=MAX_CONTENT_CHARS)
    tool_calls: list[ToolCall] | None = Field(default=None, max_length=8)
    tool_call_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _shape_matches_role(self) -> Self:
        if self.role == "user" and not self.content:
            raise ValueError("user messages need content")
        if self.role == "tool" and not (self.tool_call_id and self.content):
            raise ValueError("tool messages need tool_call_id and content")
        if self.role == "assistant" and not (self.content or self.tool_calls):
            raise ValueError("assistant messages need content or tool_calls")
        if self.role != "assistant" and self.tool_calls:
            raise ValueError("only assistant messages may carry tool_calls")
        return self


class ChatRequest(_Strict):
    model: str
    sandbox_id: str = Field(pattern=r"^sb-[A-Za-z0-9]{4,64}$")
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)

    @field_validator("model")
    @classmethod
    def _known_persona(cls, value: str) -> str:
        if value not in PERSONAS:
            raise ValueError("unknown model")
        return value

    @model_validator(mode="after")
    def _ends_with_user(self) -> Self:
        if self.messages[-1].role != "user":
            raise ValueError("the last message must come from the user")
        return self
