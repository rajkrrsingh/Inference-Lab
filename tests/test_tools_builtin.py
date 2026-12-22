import json
from typing import Any

import pytest

from inference_lab.tools.builtin import default_registry


def _run(name: str, args: str) -> tuple[bool, dict[str, Any], str]:
    outcome = default_registry().dispatch(name, args)
    return outcome.ok, json.loads(outcome.content), outcome.summary


def test_registry_exposes_exactly_the_two_tools() -> None:
    names = [s["function"]["name"] for s in default_registry().schemas()]
    assert names == ["lookup_order", "check_inventory"]


def test_lookup_order_found() -> None:
    ok, data, summary = _run("lookup_order", '{"order_id": "ORD-1001"}')
    assert ok
    assert data["order_id"] == "ORD-1001"
    assert data["status"] == "shipped"
    assert data["total"] == "699.00"  # Decimal serialised as string, not float
    assert "ORD-1001" in summary
    assert "shipped" in summary


@pytest.mark.parametrize("raw_id", ["ord-1001", "  ORD-1001  ", "Ord-1001"])
def test_lookup_order_normalises_what_models_actually_send(raw_id: str) -> None:
    ok, data, _ = _run("lookup_order", json.dumps({"order_id": raw_id}))
    assert ok
    assert data["order_id"] == "ORD-1001"


def test_lookup_order_not_found_is_a_clean_payload() -> None:
    ok, data, summary = _run("lookup_order", '{"order_id": "ORD-9999"}')
    assert not ok
    assert data["error"] == "not_found"
    assert "ORD-9999" in data["message"]
    assert "not found" in summary.lower() or "not_found" in summary


@pytest.mark.parametrize("bad", ["", "1001", "ORD-1", "ORD-1001; DROP TABLE orders", "x" * 100])
def test_lookup_order_rejects_malformed_ids(bad: str) -> None:
    ok, data, _ = _run("lookup_order", json.dumps({"order_id": bad}))
    assert not ok
    assert data["error"] == "invalid_arguments"
    assert "DROP TABLE" not in json.dumps(data)


def test_check_inventory_in_stock() -> None:
    ok, data, summary = _run("check_inventory", '{"sku": "PHN-100"}')
    assert ok
    assert data["sku"] == "PHN-100"
    assert data["price"] == "699.00"
    assert data["total_available"] == 17
    assert data["in_stock"] is True
    assert {w["warehouse"] for w in data["warehouses"]} == {"Dallas", "Reno"}
    assert "17" in summary


def test_check_inventory_out_of_stock() -> None:
    ok, data, summary = _run("check_inventory", '{"sku": "hdp-300"}')
    assert ok  # out of stock is a valid answer, not an error
    assert data["total_available"] == 0
    assert data["in_stock"] is False
    assert "out of stock" in summary.lower()


def test_check_inventory_unknown_sku() -> None:
    ok, data, _ = _run("check_inventory", '{"sku": "NOPE-1"}')
    assert not ok
    assert data["error"] == "not_found"
