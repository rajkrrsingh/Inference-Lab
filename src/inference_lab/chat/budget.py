"""Pre-flight check that a conversation fits the engine's context window.

We cannot run the tokenizer on the web tier (memory!), so we estimate conservatively:
~3 characters per token, which over-counts English and errs on the safe side.
"""

import json
from typing import Any

from inference_lab.chat.personas import Persona

CHARS_PER_TOKEN = 3
PER_MESSAGE_OVERHEAD = 6
DEFAULT_CONTEXT_LEN = 4096


class ContextTooLongError(Exception):
    pass


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def check_budget(
    persona: Persona,
    history: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    context_len: int = DEFAULT_CONTEXT_LEN,
    system_prompt: str | None = None,
) -> None:
    system = persona.system_prompt if system_prompt is None else system_prompt
    prompt = estimate_tokens(system) + estimate_tokens(json.dumps(tools))
    prompt += sum(estimate_tokens(json.dumps(m)) + PER_MESSAGE_OVERHEAD for m in history)
    if prompt + persona.max_tokens > context_len:
        raise ContextTooLongError
