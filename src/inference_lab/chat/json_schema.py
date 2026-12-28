"""The JSON schema enforced when the visitor turns "JSON output" on.

Both engines constrain decoding to it (`response_format` type `json_schema`), so the reply is
guaranteed to parse, whichever engine produced it.
"""

from typing import Any

REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "order_id": {"type": ["string", "null"]},
        "sku": {"type": ["string", "null"]},
        "needs_human": {"type": "boolean"},
    },
    "required": ["answer", "order_id", "sku", "needs_human"],
    "additionalProperties": False,
}

RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {"name": "store_reply", "strict": True, "schema": REPLY_SCHEMA},
}
