"""Pre-flight check that a conversation fits vLLM's 4096-token window.

We cannot run the tokenizer on the web tier (memory!), so we estimate conservatively:
~3 characters per token, which over-counts English and errs on the safe side.
"""

import json
from typing import Any

from inference_lab.chat.personas import Persona
from inference_lab.gpu.vllm_cmd import MAX_MODEL_LEN

CHARS_PER_TOKEN = 3
PER_MESSAGE_OVERHEAD = 6


class ContextTooLongError(Exception):
    pass


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def check_budget(
    persona: Persona, history: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> None:
    prompt = estimate_tokens(persona.system_prompt) + estimate_tokens(json.dumps(tools))
    prompt += sum(estimate_tokens(json.dumps(m)) + PER_MESSAGE_OVERHEAD for m in history)
    if prompt + persona.max_tokens > MAX_MODEL_LEN:
        raise ContextTooLongError
