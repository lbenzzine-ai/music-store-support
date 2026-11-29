"""Invoice tools (4).

customer_id is NOT a tool argument. Each tool reads it from graph state through
LangGraph's InjectedState, so the LLM never sees it as a parameter and can't
choose, change or invent whose invoices are read. See music_support/state.py.

Every tool:
- refuses unless the state says the customer is verified
- uses run_query() with :parameters
- returns {"count": n, "results": [...]}, so "no results" is explicit
"""

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from music_support.db import run_query

MAX_ROWS = 25

NOT_VERIFIED = {
    "error": "not_verified",
    "message": "The customer has not been verified, so account data can't be shown.",
    "count": 0,
    "results": [],
}


def _verified_customer_id(state: dict) -> int | None:
    """Return the verified customer's ID from state, or None if not verified."""
    if not state.get("is_verified") or state.get("customer_id") is None:
        return None
    return int(state["customer_id"])


def _result(rows: list[dict]) -> dict:
    return {"count": len(rows), "results": rows}


@tool
def get_invoices(state: Annotated[dict, InjectedState]) -> dict:
    """List the verified customer's invoices, newest first, with date and total."""
    customer_id = _verified_customer_id(state)
    if customer_id is None:
        return NOT_VERIFIED
    rows = run_query(
        """
        SELECT InvoiceId AS invoice_id, date(InvoiceDate) AS date, Total AS total,
               BillingCity AS city, BillingCountry AS country
        FROM Invoice
        WHERE CustomerId = :customer_id
        ORDER BY InvoiceDate DESC, InvoiceId DESC
        LIMIT :limit
        """,
        {"customer_id": customer_id, "limit": MAX_ROWS},
    )
    return _result(rows)


@tool
def get_purchased_tracks_by_price(state: Annotated[dict, InjectedState]) -> dict:
    """List tracks the verified customer has bought, most expensive first."""
    customer_id = _verified_customer_id(state)
    if customer_id is None:
        return NOT_VERIFIED
    rows = run_query(
        """
        SELECT t.Name AS track, ar.Name AS artist, il.UnitPrice AS price,
               i.InvoiceId AS invoice_id, date(i.InvoiceDate) AS date
        FROM InvoiceLine il
        JOIN Invoice i ON i.InvoiceId = il.InvoiceId
        JOIN Track t   ON t.TrackId   = il.TrackId
        JOIN Album al  ON al.AlbumId  = t.AlbumId
        JOIN Artist ar ON ar.ArtistId = al.ArtistId
        WHERE i.CustomerId = :customer_id
        ORDER BY il.UnitPrice DESC, i.InvoiceDate DESC, t.Name
        LIMIT :limit
        """,
        {"customer_id": customer_id, "limit": MAX_ROWS},
    )
    return _result(rows)


@tool
def get_support_rep(state: Annotated[dict, InjectedState]) -> dict:
    """Get the name, title and contact details of the verified customer's support rep."""
    customer_id = _verified_customer_id(state)
    if customer_id is None:
        return NOT_VERIFIED
    rows = run_query(
        """
        SELECT e.FirstName || ' ' || e.LastName AS name, e.Title AS title,
               e.Email AS email, e.Phone AS phone
        FROM Customer c
        JOIN Employee e ON e.EmployeeId = c.SupportRepId
        WHERE c.CustomerId = :customer_id
        """,
        {"customer_id": customer_id},
    )
    return _result(rows)


@tool
def get_invoice_line_items(invoice_id: int, state: Annotated[dict, InjectedState]) -> dict:
    """List the tracks on one of the verified customer's invoices, with prices.

    Only works for invoices that belong to the verified customer. Any other
    invoice ID returns no results, so one customer can't read another's invoice.
    """
    customer_id = _verified_customer_id(state)
    if customer_id is None:
        return NOT_VERIFIED
    rows = run_query(
        """
        SELECT t.Name AS track, ar.Name AS artist, il.UnitPrice AS price, il.Quantity AS quantity
        FROM InvoiceLine il
        JOIN Invoice i ON i.InvoiceId = il.InvoiceId
        JOIN Track t   ON t.TrackId   = il.TrackId
        JOIN Album al  ON al.AlbumId  = t.AlbumId
        JOIN Artist ar ON ar.ArtistId = al.ArtistId
        WHERE il.InvoiceId = :invoice_id
          AND i.CustomerId = :customer_id
        ORDER BY il.InvoiceLineId
        """,
        {"invoice_id": int(invoice_id), "customer_id": customer_id},
    )
    result = _result(rows)
    result["invoice_total"] = round(sum(r["price"] * r["quantity"] for r in rows), 2)
    return result


INVOICE_TOOLS = [
    get_invoices,
    get_purchased_tracks_by_price,
    get_support_rep,
    get_invoice_line_items,
]
