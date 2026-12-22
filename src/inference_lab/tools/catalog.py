"""In-memory sample dataset. Read-only (MappingProxyType) so no request can mutate it.

Sample IDs shown in the UI: orders ORD-1001..ORD-1004; SKUs PHN-100, LAP-200, HDP-300, WTC-400.
"""

from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from types import MappingProxyType

from inference_lab.tools.models import (
    InventoryItem,
    Order,
    OrderLine,
    OrderStatus,
    StockLevel,
)

_items = [
    InventoryItem(
        sku="PHN-100",
        name="Phone X1",
        price=Decimal("699.00"),
        stock=(
            StockLevel(warehouse="Dallas", quantity=12),
            StockLevel(warehouse="Reno", quantity=5),
        ),
    ),
    InventoryItem(
        sku="LAP-200",
        name="Laptop Pro 14",
        price=Decimal("1299.99"),
        stock=(
            StockLevel(warehouse="Dallas", quantity=3),
            StockLevel(warehouse="Reno", quantity=0),
        ),
    ),
    InventoryItem(
        sku="HDP-300",
        name="NoiseGuard Headphones",
        price=Decimal("179.00"),
        stock=(
            StockLevel(warehouse="Dallas", quantity=0),
            StockLevel(warehouse="Reno", quantity=0),
        ),
    ),
    InventoryItem(
        sku="WTC-400",
        name="Pulse Smartwatch",
        price=Decimal("249.50"),
        stock=(StockLevel(warehouse="Dallas", quantity=2),),
    ),
]

_orders = [
    Order(
        order_id="ORD-1001",
        status=OrderStatus.SHIPPED,
        lines=(OrderLine(sku="PHN-100", name="Phone X1", quantity=1),),
        total=Decimal("699.00"),
        carrier="UPS",
        tracking_number="1Z999AA10123456784",
        estimated_delivery=date(2026, 12, 23),
    ),
    Order(
        order_id="ORD-1002",
        status=OrderStatus.IN_TRANSIT,
        lines=(
            OrderLine(sku="LAP-200", name="Laptop Pro 14", quantity=1),
            OrderLine(sku="WTC-400", name="Pulse Smartwatch", quantity=1),
        ),
        total=Decimal("1549.49"),
        carrier="FedEx",
        tracking_number="794644790138",
        estimated_delivery=date(2026, 12, 22),
    ),
    Order(
        order_id="ORD-1003",
        status=OrderStatus.DELIVERED,
        lines=(OrderLine(sku="HDP-300", name="NoiseGuard Headphones", quantity=2),),
        total=Decimal("358.00"),
        carrier="DHL",
        tracking_number="JD014600006281",
        estimated_delivery=date(2026, 12, 10),
        note="Delivered to the front door.",
    ),
    Order(
        order_id="ORD-1004",
        status=OrderStatus.DELAYED,
        lines=(OrderLine(sku="LAP-200", name="Laptop Pro 14", quantity=1),),
        total=Decimal("1299.99"),
        carrier="UPS",
        tracking_number="1Z999AA10987654321",
        estimated_delivery=date(2026, 12, 28),
        note="Delayed by weather at the regional hub; new estimate may change.",
    ),
]

INVENTORY: Mapping[str, InventoryItem] = MappingProxyType({i.sku: i for i in _items})
ORDERS: Mapping[str, Order] = MappingProxyType({o.order_id: o for o in _orders})
