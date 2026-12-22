from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class OrderStatus(StrEnum):
    PROCESSING = "processing"
    SHIPPED = "shipped"
    IN_TRANSIT = "in_transit"
    DELIVERED = "delivered"
    DELAYED = "delayed"


class OrderLine(_Frozen):
    sku: str
    name: str
    quantity: int


class Order(_Frozen):
    order_id: str
    status: OrderStatus
    lines: tuple[OrderLine, ...]
    total: Decimal
    carrier: str | None = None
    tracking_number: str | None = None
    estimated_delivery: date | None = None
    note: str | None = None


class StockLevel(_Frozen):
    warehouse: str
    quantity: int


class InventoryItem(_Frozen):
    sku: str
    name: str
    price: Decimal
    stock: tuple[StockLevel, ...]
