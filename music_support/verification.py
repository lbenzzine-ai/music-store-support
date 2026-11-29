"""Identity verification.

This file holds the deterministic part: turning what a customer typed (an ID,
an email or a phone number) into a verified customer record from the database.
No LLM is involved, so the result is predictable and fully testable.

TODO (week 2, Sat): the graph node that interrupts to ask for these details,
calls find_customer(), and on success stores customer_id in state.
"""

import re

from music_support.db import run_query

MAX_ID_DIGITS = 6        # customer IDs are short; longer digit strings are phone numbers
MIN_PHONE_DIGITS = 7     # fewer digits than this is too little to match a phone safely


def normalize_phone(phone: str) -> str:
    """Keep digits only, so '+1 (555) 123-4567' and '15551234567' match."""
    return re.sub(r"\D", "", phone or "")


def normalize_email(email: str) -> str:
    """Trim and lowercase, so 'Luis@Example.com ' matches 'luis@example.com'."""
    return (email or "").strip().lower()


def _customer(row: dict) -> dict:
    return {
        "customer_id": row["CustomerId"],
        "first_name": row["FirstName"],
        "last_name": row["LastName"],
    }


def _by_id(customer_id: int) -> dict | None:
    rows = run_query(
        "SELECT CustomerId, FirstName, LastName FROM Customer WHERE CustomerId = :id",
        {"id": customer_id},
    )
    return _customer(rows[0]) if rows else None


def _by_email(email: str) -> dict | None:
    rows = run_query(
        "SELECT CustomerId, FirstName, LastName FROM Customer WHERE lower(Email) = :email",
        {"email": normalize_email(email)},
    )
    return _customer(rows[0]) if len(rows) == 1 else None


def _by_phone(phone: str) -> dict | None:
    """Match on digits only. Phones are stored in mixed formats, so we compare in Python.

    An exact digit match wins. Otherwise a number typed without its country code
    (e.g. '12 3923-5555' for '+55 (12) 3923-5555') matches only if exactly one
    customer's number ends with those digits.
    """
    digits = normalize_phone(phone)
    if len(digits) < MIN_PHONE_DIGITS:
        return None
    rows = run_query(
        "SELECT CustomerId, FirstName, LastName, Phone FROM Customer WHERE Phone IS NOT NULL"
    )
    exact = [r for r in rows if normalize_phone(r["Phone"]) == digits]
    if len(exact) == 1:
        return _customer(exact[0])
    suffix = [r for r in rows if normalize_phone(r["Phone"]).endswith(digits)]
    return _customer(suffix[0]) if len(suffix) == 1 else None


def find_customer(identifier: str) -> dict | None:
    """Look up a customer from a customer ID, email or phone number.

    Returns {"customer_id", "first_name", "last_name"} for exactly one match,
    or None if there is no match or the input could match more than one customer.
    """
    text = (identifier or "").strip()
    if not text:
        return None
    if "@" in text:
        return _by_email(text)
    if text.isdigit() and len(text) <= MAX_ID_DIGITS:
        return _by_id(int(text))
    return _by_phone(text)
