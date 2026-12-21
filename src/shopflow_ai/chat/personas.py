"""The three personas. `id` is exactly the OpenAI `model` value vLLM serves.

The system prompt is owned by the SERVER: the browser can pick a persona but cannot rewrite
its instructions. Prompts stay short because the whole context window is only 4096 tokens.
"""

from dataclasses import dataclass

from shopflow_ai.gpu.vllm_cmd import BASE_MODEL
from shopflow_ai.tools.catalog import INVENTORY


@dataclass(frozen=True, slots=True)
class Persona:
    id: str
    label: str
    description: str
    system_prompt: str
    temperature: float
    max_tokens: int
    repetition_penalty: float | None = None
    experimental: bool = False


def _catalog_line() -> str:
    # Generated from the real catalog so the prompt can never drift from the data.
    return "; ".join(f"{i.sku} {i.name} ${i.price}" for i in INVENTORY.values())


_TOOL_RULES = (
    "You have two tools. Call lookup_order for any question about an order (IDs look like "
    "ORD-1001). Call check_inventory for stock or price of a product (SKUs look like PHN-100). "
    "Never guess order or stock details: call the tool, then answer using only its result. "
    "Always reply in plain conversational text, never JSON."
)

_BASE_PROMPT = (
    "You are the friendly greeter of ShopFlow, an online electronics store. Welcome customers, "
    "answer general questions briefly, and help with orders and stock. "
    f"Catalog: {_catalog_line()}. {_TOOL_RULES}"
)

_ECOMMERCE_PROMPT = (
    "You are ShopFlow's shopping assistant. Recommend products and help customers find their "
    "orders. Recommend only items from this catalog: "
    f"{_catalog_line()}. {_TOOL_RULES}"
)

_SUPPORT_PROMPT = (
    "You are ShopFlow's customer support agent. Policy: returns accepted within 30 days of "
    "delivery if the item is unused and in original packaging; refunds arrive in 5-7 business "
    "days; damaged or defective items are replaced or refunded free of charge. Never invent "
    "order details, amounts or policies that are not stated here; if unsure, say you will "
    f"escalate to a human agent. Catalog: {_catalog_line()}. {_TOOL_RULES}"
)

PERSONAS: dict[str, Persona] = {
    p.id: p
    for p in (
        Persona(
            id=BASE_MODEL,
            label="General Store Greeter",
            description="Base Qwen2.5-1.5B. Most reliable at tool calling.",
            system_prompt=_BASE_PROMPT,
            temperature=0.4,
            max_tokens=512,
        ),
        Persona(
            id="ecommerce",
            label="Product & Order Specialist",
            description="E-commerce LoRA adapter. Experimental: may be terse.",
            system_prompt=_ECOMMERCE_PROMPT,
            temperature=0.3,
            max_tokens=400,
            repetition_penalty=1.1,
            experimental=True,
        ),
        Persona(
            id="support",
            label="Support Agent",
            description="Support LoRA adapter. Experimental: verify its answers.",
            system_prompt=_SUPPORT_PROMPT,
            temperature=0.3,
            max_tokens=400,
            repetition_penalty=1.1,
            experimental=True,
        ),
    )
}
