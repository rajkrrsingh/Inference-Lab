"""Request schemas. Strict (`extra="forbid"`) and size-capped: the browser is untrusted."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from inference_lab.chat.personas import BASE_PERSONA, PERSONAS
from inference_lab.gpu.engines import (
    DEFAULT_GPU,
    DEFAULT_MODEL,
    Engine,
    GpuType,
    ModelId,
    model_info,
    validate_model_id,
)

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


class ChatSettings(_Strict):
    """What the visitor can change per message."""

    tools: bool = True
    json_output: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)  # None = persona default


class ChatRequest(_Strict):
    persona: str = BASE_PERSONA
    sandbox_id: str = Field(pattern=r"^sb-[A-Za-z0-9]{4,64}$")
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)
    # What the GPU was launched with. Only shapes our own request to the visitor's own GPU,
    # and labels the metrics, so trusting the browser here cannot hurt anyone else.
    engine: Engine = "vllm"
    model: ModelId = DEFAULT_MODEL
    gpu: GpuType = DEFAULT_GPU
    context_len: int = Field(default=4096, ge=1024, le=32768)
    settings: ChatSettings = Field(default_factory=ChatSettings)

    @field_validator("persona")
    @classmethod
    def _known_persona(cls, value: str) -> str:
        if value not in PERSONAS:
            raise ValueError("unknown persona")
        return value

    @field_validator("model")
    @classmethod
    def _model(cls, value: str) -> str:
        return validate_model_id(value)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.messages[-1].role != "user":
            raise ValueError("the last message must come from the user")
        if PERSONAS[self.persona].adapter and not model_info(self.model).lora:
            raise ValueError("this persona's LoRA adapter only exists on Qwen2.5-1.5B")
        return self
