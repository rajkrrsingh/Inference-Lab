"""Builders for fake vLLM (OpenAI-format) SSE responses, and a parser for OUR SSE output."""

import json
from typing import Any

import httpx


def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def usage_chunk(completion_tokens: int) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": completion_tokens,
            "total_tokens": 10 + completion_tokens,
        },
    }


def sse_response(chunks: list[dict[str, Any]]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def text_response(*parts: str) -> httpx.Response:
    chunks = [chunk({"role": "assistant", "content": ""})]
    chunks += [chunk({"content": p}) for p in parts]
    chunks += [chunk({}, "stop"), usage_chunk(len(parts))]
    return sse_response(chunks)


def tool_call_response(
    name: str, arg_parts: list[str], call_id: str = "call_1", finish: str = "tool_calls"
) -> httpx.Response:
    """A tool call whose JSON arguments arrive fragmented across chunks, like real vLLM."""
    first = {
        "role": "assistant",
        "tool_calls": [
            {
                "index": 0,
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": ""},
            }
        ],
    }
    chunks = [chunk(first)]
    chunks += [
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": part}}]}) for part in arg_parts
    ]
    chunks += [chunk({}, finish), usage_chunk(len(arg_parts) + 1)]
    return sse_response(chunks)


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse OUR endpoint's SSE output into (event, data) pairs, skipping keep-alive comments."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        event, data = "message", None
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = line.removeprefix("data:").strip()
        if data is not None:
            events.append((event, json.loads(data)))
    return events
