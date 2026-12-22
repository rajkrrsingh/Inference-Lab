"""The two concrete tools plus the registry that exposes them."""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from inference_lab.tools.catalog import INVENTORY, ORDERS
from inference_lab.tools.errors import NotFoundError
from inference_lab.tools.models import Order, StockLevel
from inference_lab.tools.registry import Tool, ToolRegistry, ToolResult


def _normalise(value: object) -> object:
    """LLMs send 'ord-1001' or ' ORD-1001 '. Be liberal in what we accept, strict after."""
    return value.strip().upper() if isinstance(value, str) else value


class LookupOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        description="Order identifier, for example ORD-1001.",
        pattern=r"^ORD-\d{4}$",
        max_length=16,
    )

    @field_validator("order_id", mode="before")
    @classmethod
    def _clean(cls, value: object) -> object:
        return _normalise(value)


class CheckInventoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku: str = Field(
        description="Product SKU, for example PHN-100.",
        pattern=r"^[A-Z0-9]+(?:-[A-Z0-9]+)*$",
        max_length=24,
    )

    @field_validator("sku", mode="before")
    @classmethod
    def _clean(cls, value: object) -> object:
        return _normalise(value)


class InventoryResult(BaseModel):
    sku: str
    name: str
    price: Decimal
    total_available: int
    in_stock: bool
    warehouses: tuple[StockLevel, ...]


def lookup_order(args: LookupOrderArgs) -> ToolResult:
    order: Order | None = ORDERS.get(args.order_id)
    if order is None:
        raise NotFoundError(f"No order found with id {args.order_id}.")
    return ToolResult(data=order, summary=f"{order.order_id}: {order.status.value}")


def check_inventory(args: CheckInventoryArgs) -> ToolResult:
    item = INVENTORY.get(args.sku)
    if item is None:
        raise NotFoundError(f"No product found with SKU {args.sku}.")
    total = sum(level.quantity for level in item.stock)
    summary = f"{item.sku}: {total} in stock" if total else f"{item.sku}: out of stock"
    return ToolResult(
        data=InventoryResult(
            sku=item.sku,
            name=item.name,
            price=item.price,
            total_available=total,
            in_stock=total > 0,
            warehouses=item.stock,
        ),
        summary=summary,
    )


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            "lookup_order",
            "Look up a customer order by order ID: status, items, carrier, tracking, ETA.",
            LookupOrderArgs,
            lookup_order,
        )
    )
    registry.register(
        Tool(
            "check_inventory",
            "Check stock levels (per warehouse) and price for a product SKU.",
            CheckInventoryArgs,
            check_inventory,
        )
    )
    return registry
