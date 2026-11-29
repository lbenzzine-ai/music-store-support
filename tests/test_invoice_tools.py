"""Tests for the 4 invoice tools, against the real Chinook data.

The tools read customer_id from graph state. In tests we pass that state in
directly, the same way LangGraph injects it at run time.
"""

from music_support.tools.invoice import (
    INVOICE_TOOLS,
    get_invoice_line_items,
    get_invoices,
    get_purchased_tracks_by_price,
    get_support_rep,
)

VERIFIED_1 = {"is_verified": True, "customer_id": 1}
UNVERIFIED = {"is_verified": False, "customer_id": None}


def test_four_invoice_tools():
    assert len(INVOICE_TOOLS) == 4


def test_model_never_sees_customer_id_or_state():
    for t in INVOICE_TOOLS:
        visible_args = set(t.tool_call_schema.model_json_schema().get("properties", {}))
        assert "customer_id" not in visible_args
        assert "state" not in visible_args


def test_invoices_newest_first_with_exact_total():
    out = get_invoices.invoke({"state": VERIFIED_1})
    assert out["count"] == 7
    latest = out["results"][0]
    assert latest["invoice_id"] == 382
    assert latest["total"] == 8.91


def test_purchased_tracks_sorted_by_price():
    out = get_purchased_tracks_by_price.invoke({"state": VERIFIED_1})
    prices = [r["price"] for r in out["results"]]
    assert prices == sorted(prices, reverse=True)


def test_support_rep():
    out = get_support_rep.invoke({"state": VERIFIED_1})
    assert out["results"][0]["name"] == "Jane Peacock"


def test_line_items_add_up_to_invoice_total():
    out = get_invoice_line_items.invoke({"invoice_id": 382, "state": VERIFIED_1})
    assert out["count"] == 9
    assert out["invoice_total"] == 8.91


def test_cannot_read_another_customers_invoice():
    # Invoice 1 belongs to customer 2, not customer 1.
    out = get_invoice_line_items.invoke({"invoice_id": 1, "state": VERIFIED_1})
    assert out["count"] == 0


def test_every_tool_refuses_when_not_verified():
    calls = [
        (get_invoices, {}),
        (get_purchased_tracks_by_price, {}),
        (get_support_rep, {}),
        (get_invoice_line_items, {"invoice_id": 382}),
    ]
    for t, args in calls:
        out = t.invoke({**args, "state": UNVERIFIED})
        assert out["error"] == "not_verified"
        assert out["results"] == []


def test_customer_id_without_verified_flag_is_refused():
    out = get_invoices.invoke({"state": {"customer_id": 1}})
    assert out["error"] == "not_verified"
