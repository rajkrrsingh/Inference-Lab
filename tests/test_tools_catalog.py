from decimal import Decimal

import pytest

from inference_lab.tools.catalog import INVENTORY, ORDERS
from inference_lab.tools.models import OrderStatus


def test_sample_orders_cover_every_status_we_demo() -> None:
    assert set(ORDERS) >= {"ORD-1001", "ORD-1002", "ORD-1003", "ORD-1004"}
    statuses = {o.status for o in ORDERS.values()}
    assert {
        OrderStatus.SHIPPED,
        OrderStatus.IN_TRANSIT,
        OrderStatus.DELIVERED,
        OrderStatus.DELAYED,
    } <= statuses


def test_every_order_line_references_a_real_sku() -> None:
    for order in ORDERS.values():
        for line in order.lines:
            assert line.sku in INVENTORY, f"{order.order_id} references unknown {line.sku}"


def test_order_totals_match_line_prices() -> None:
    """Referential integrity: totals are derivable from the catalog (Decimal, exact)."""
    for order in ORDERS.values():
        expected = sum((INVENTORY[ln.sku].price * ln.quantity for ln in order.lines), Decimal(0))
        assert order.total == expected, order.order_id


def test_money_is_decimal_never_float() -> None:
    for item in INVENTORY.values():
        assert isinstance(item.price, Decimal)


def test_catalog_has_in_stock_and_out_of_stock_skus() -> None:
    totals = [sum(s.quantity for s in item.stock) for item in INVENTORY.values()]
    assert any(t == 0 for t in totals)
    assert any(t > 0 for t in totals)


def test_catalog_is_read_only() -> None:
    with pytest.raises(TypeError):
        ORDERS["ORD-9999"] = ORDERS["ORD-1001"]  # type: ignore[index]
