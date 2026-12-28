"""The chat orchestration loop: stream from the engine, run tools, stream again, emit SSE events.

The same loop serves vLLM and SGLang; `request_kwargs` is the only engine-specific part.

Event contract (each is `SseEvent(event, data)`):
  token    {"text"}                         one per content delta
  tool     {"id","name","arguments","ok","summary"}
  messages {"messages": [...]}              new assistant/tool messages for browser history
  metrics  {ttft_ms, itl_ms, tps, completion_tokens, latency_ms, total_ms, engine, model, ...}
  error    {"code","message"}               generic text only, never raw upstream detail
  done     {}                               always last
"""

import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, cast

import openai
from openai import AsyncOpenAI, omit

from inference_lab.chat.json_schema import RESPONSE_FORMAT
from inference_lab.chat.metrics import StreamMetrics
from inference_lab.chat.personas import Persona
from inference_lab.chat.schemas import ChatSettings
from inference_lab.gpu.engines import DEFAULT_MODEL, model_info
from inference_lab.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3
MAX_TOOL_CALLS_PER_ROUND = 4
MAX_ARGS_CHARS = 2000


@dataclass(frozen=True, slots=True)
class SseEvent:
    event: str
    data: dict[str, Any]


@dataclass(slots=True)
class _PendingCall:
    id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass(slots=True)
class _Round:
    text: str = ""
    calls: dict[int, _PendingCall] = field(default_factory=dict)


def request_kwargs(
    *, engine: str, model: str, persona: Persona, settings: ChatSettings
) -> dict[str, Any]:
    """The per-engine differences in how a request names the model and passes extras."""
    extra: dict[str, Any] = {}
    if persona.repetition_penalty:
        extra["repetition_penalty"] = persona.repetition_penalty
    if model_info(model).qwen3:
        # Qwen3 thinks out loud by default; off, so both engines answer the same way.
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    name = model
    if persona.adapter:
        if engine == "vllm":
            name = persona.adapter  # vLLM serves each adapter under its own model name
        else:
            extra["lora_path"] = persona.adapter  # SGLang picks the adapter per request
    temperature = persona.temperature if settings.temperature is None else settings.temperature
    return {
        "model": name,
        "max_tokens": persona.max_tokens,
        "temperature": temperature,
        "extra_body": extra or None,
    }


def describe_error(exc: Exception) -> SseEvent:
    """Map any failure to fixed, user-safe text. Upstream bodies are never forwarded."""
    code, message = "internal_error", "Unexpected error. Please try again."
    if isinstance(exc, openai.APIConnectionError):  # includes timeouts
        code = "gpu_unreachable"
        message = "Could not reach the GPU server. It may have stopped; start it again."
    elif isinstance(exc, openai.AuthenticationError):
        code, message = "gpu_auth", "The GPU server rejected the session key. Restart the GPU."
    elif isinstance(exc, openai.BadRequestError):
        code = "bad_request"
        message = "The GPU server rejected the request. The conversation may be too long."
    elif isinstance(exc, openai.APIStatusError):
        code, message = "gpu_error", f"GPU server error ({exc.status_code})."
    elif isinstance(exc, openai.APIError):
        code, message = "gpu_error", "The GPU stream was interrupted."
    else:
        logger.error("Unexpected chat error: %s", type(exc).__name__)  # type only, no text
    return SseEvent("error", {"code": code, "message": message})


async def run_chat(
    *,
    client: AsyncOpenAI,
    persona: Persona,
    history: list[dict[str, Any]],
    registry: ToolRegistry,
    settings: ChatSettings | None = None,
    engine: str = "vllm",
    model: str = DEFAULT_MODEL,
    labels: dict[str, Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> AsyncIterator[SseEvent]:
    settings = settings or ChatSettings()
    metrics = StreamMetrics(clock)
    # The server owns the system prompt: client-supplied system messages are discarded.
    system = persona.prompt(tools=settings.tools, json_output=settings.json_output)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        *(m for m in history if m.get("role") != "system"),
    ]
    new_messages: list[dict[str, Any]] = []
    tool_schemas = registry.schemas()
    base_kwargs = request_kwargs(engine=engine, model=model, persona=persona, settings=settings)
    tool_rounds = max_tool_rounds if settings.tools else 0
    answer_now = False  # JSON + tools: the model answered in text, so ask again with the schema

    try:
        # +1 for the text answer, +1 for a possible schema answer after a discarded draft.
        for round_index in range(tool_rounds + 2):
            offer_tools = round_index < tool_rounds and not answer_now
            # Tools and a forced schema do not mix in one request on either engine, so the
            # schema is only enforced on rounds that answer in text.
            use_schema = settings.json_output and not offer_tools
            # JSON + tools: a text reply from a tool round is not schema-checked; hide it.
            hidden = settings.json_output and offer_tools
            metrics.begin_round()
            current = _Round()

            stream = await client.chat.completions.create(
                messages=cast(Any, messages),
                tools=cast(Any, tool_schemas) if offer_tools else omit,
                response_format=cast(Any, RESPONSE_FORMAT) if use_schema else omit,
                stream=True,
                stream_options={"include_usage": True},
                **base_kwargs,
            )
            # `async with` closes the upstream HTTP stream if the browser disconnects, which
            # lets the engine abort the generation instead of burning GPU on an abandoned reply.
            async with stream:
                async for chunk in stream:
                    if chunk.usage is not None:
                        metrics.set_round_tokens(chunk.usage.completion_tokens)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        metrics.on_chunk(visible=not hidden)
                        current.text += delta.content
                        if not hidden:
                            yield SseEvent("token", {"text": delta.content})
                    elif delta.tool_calls:
                        metrics.on_chunk()
                    for tc in delta.tool_calls or []:
                        pending = current.calls.setdefault(tc.index, _PendingCall())
                        pending.id = tc.id or pending.id
                        if tc.function:
                            pending.name += tc.function.name or ""
                            pending.arguments += tc.function.arguments or ""

            # Run tools whenever the model asked for them, NOT only when finish_reason says
            # "tool_calls": vLLM reports "stop" when tool_choice is forced (smoke-run finding).
            if not current.calls or not offer_tools:
                if hidden:
                    answer_now = True  # discard the unchecked draft; answer with the schema
                    continue
                if current.text:
                    new_messages.append({"role": "assistant", "content": current.text})
                break

            calls = [current.calls[i] for i in sorted(current.calls)][:MAX_TOOL_CALLS_PER_ROUND]
            for call in calls:
                call.id = (call.id or f"call_{uuid.uuid4().hex[:12]}")[:64]
                call.name = call.name[:64]
                call.arguments = call.arguments[:MAX_ARGS_CHARS]
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": (None if hidden else current.text) or None,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    }
                    for c in calls
                ],
            }
            messages.append(assistant_msg)
            new_messages.append(assistant_msg)

            for call in calls:
                outcome = registry.dispatch(call.name, call.arguments)
                yield SseEvent(
                    "tool",
                    {
                        "id": call.id,
                        "name": call.name,
                        "arguments": call.arguments[:200],
                        "ok": outcome.ok,
                        "summary": outcome.summary,
                    },
                )
                tool_msg = {"role": "tool", "tool_call_id": call.id, "content": outcome.content}
                messages.append(tool_msg)
                new_messages.append(tool_msg)
            # JSON + tools: once tool results are in, answer with the schema straight away
            # rather than offering tools again and risking another discarded draft.
            answer_now = settings.json_output
    except Exception as exc:
        yield describe_error(exc)
        yield SseEvent("done", {})
        return

    yield SseEvent("messages", {"messages": new_messages})
    yield SseEvent("metrics", {**metrics.snapshot().to_dict(), **(labels or {})})
    yield SseEvent("done", {})
