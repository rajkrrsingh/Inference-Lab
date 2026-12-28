"""The three personas.

A persona is a role prompt plus, for two of them, a LoRA adapter that only exists on
Qwen2.5-1.5B. The system prompt is owned by the SERVER: the browser can pick a persona and
toggle tools/JSON but cannot rewrite the instructions. Prompts stay short because the
context window may be only 4096 tokens.
"""

from dataclasses import dataclass

from inference_lab.tools.catalog import INVENTORY


def _catalog_line() -> str:
    # Generated from the real catalog so the prompt can never drift from the data.
    return "; ".join(f"{i.sku} {i.name} ${i.price}" for i in INVENTORY.values())


_TOOL_RULES = (
    "You have two tools. Call lookup_order for any question about an order (IDs look like "
    "ORD-1001). Call check_inventory for stock or price of a product (SKUs look like PHN-100). "
    "Never guess order or stock details: call the tool, then answer using only its result."
)
_NO_TOOL_RULES = (
    "You cannot look up orders or live stock right now; say so instead of guessing details."
)
_PLAIN = "Always reply in plain conversational text, never JSON."
_JSON = (
    "Reply only with a JSON object with the keys answer (your reply as text), order_id, "
    "sku (null when not relevant) and needs_human (true if a human agent must step in)."
)


@dataclass(frozen=True, slots=True)
class Persona:
    id: str
    label: str
    description: str
    intro: str
    temperature: float
    max_tokens: int
    adapter: str | None = None  # LoRA adapter name; None = the base model itself
    repetition_penalty: float | None = None
    experimental: bool = False

    def prompt(self, *, tools: bool = True, json_output: bool = False) -> str:
        rules = _TOOL_RULES if tools else _NO_TOOL_RULES
        return (
            f"{self.intro} Catalog: {_catalog_line()}. {rules} {_JSON if json_output else _PLAIN}"
        )

    @property
    def system_prompt(self) -> str:
        """The default prompt: tools on, plain text."""
        return self.prompt()


_BASE_INTRO = (
    "You are the friendly greeter of a demo online electronics store. Welcome customers, "
    "answer general questions briefly, and help with orders and stock."
)
_ECOMMERCE_INTRO = (
    "You are the store's shopping assistant. Recommend products and help customers find their "
    "orders. Recommend only items from the catalog."
)
_SUPPORT_INTRO = (
    "You are the store's customer support agent. Policy: returns accepted within 30 days of "
    "delivery if the item is unused and in original packaging; refunds arrive in 5-7 business "
    "days; damaged or defective items are replaced or refunded free of charge. Never invent "
    "order details, amounts or policies that are not stated here; if unsure, say you will "
    "escalate to a human agent."
)

BASE_PERSONA = "base"

PERSONAS: dict[str, Persona] = {
    p.id: p
    for p in (
        Persona(
            id=BASE_PERSONA,
            label="General Store Greeter",
            description="The base model itself. Most reliable at tool calling.",
            intro=_BASE_INTRO,
            temperature=0.4,
            max_tokens=512,
        ),
        Persona(
            id="ecommerce",
            label="Product & Order Specialist",
            description="E-commerce LoRA adapter (Qwen2.5-1.5B only). Experimental: may be terse.",
            intro=_ECOMMERCE_INTRO,
            temperature=0.3,
            max_tokens=400,
            adapter="ecommerce",
            repetition_penalty=1.1,
            experimental=True,
        ),
        Persona(
            id="support",
            label="Support Agent",
            description="Support LoRA adapter (Qwen2.5-1.5B only). Experimental: verify answers.",
            intro=_SUPPORT_INTRO,
            temperature=0.3,
            max_tokens=400,
            adapter="support",
            repetition_penalty=1.1,
            experimental=True,
        ),
    )
}
