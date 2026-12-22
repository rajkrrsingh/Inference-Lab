"""The chat orchestration loop: stream from vLLM, run tools, stream again, emit SSE events.

Event contract (each is `SseEvent(event, data)`):
  token    {"text"}                         one per content delta
  tool     {"id","name","arguments","ok","summary"}
  messages {"messages": [...]}              new assistant/tool messages for browser history
  metrics  {ttft_ms, itl_ms, tps, completion_tokens, total_ms}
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

from inference_lab.chat.metrics import StreamMetrics
from inference_lab.chat.personas import Persona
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
    clock: Callable[[], float] = time.perf_counter,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> AsyncIterator[SseEvent]:
    metrics = StreamMetrics(clock)
    # The server owns the system prompt: client-supplied system messages are discarded.
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": persona.system_prompt},
        *(m for m in history if m.get("role") != "system"),
    ]
    new_messages: list[dict[str, Any]] = []
    tool_schemas = registry.schemas()

    try:
        for round_index in range(max_tool_rounds + 1):
            allow_tools = round_index < max_tool_rounds  # last round must answer in text
            metrics.begin_round()
            current = _Round()

            stream = await client.chat.completions.create(
                model=persona.id,
                messages=cast(Any, messages),
                tools=cast(Any, tool_schemas) if allow_tools else omit,
                stream=True,
                stream_options={"include_usage": True},
                max_tokens=persona.max_tokens,
                temperature=persona.temperature,
                extra_body=(
                    {"repetition_penalty": persona.repetition_penalty}
                    if persona.repetition_penalty
                    else None
                ),
            )
            # `async with` closes the upstream HTTP stream if the browser disconnects, which
            # lets vLLM abort the generation instead of burning GPU on an abandoned reply.
            async with stream:
                async for chunk in stream:
                    if chunk.usage is not None:
                        metrics.set_round_tokens(chunk.usage.completion_tokens)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        metrics.on_chunk()
                        current.text += delta.content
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
            if not current.calls or not allow_tools:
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
                "content": current.text or None,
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
    except Exception as exc:
        yield describe_error(exc)
        yield SseEvent("done", {})
        return

    yield SseEvent("messages", {"messages": new_messages})
    yield SseEvent("metrics", metrics.snapshot().to_dict())
    yield SseEvent("done", {})
