"""Identity verification.

Two parts, neither of which uses an LLM, so both are predictable and testable:

1. find_customer(): turns what a customer typed (an ID, an email or a phone
   number) into one customer record from the database, or None.
2. verify_node(): the graph step that runs before the supervisor. If the chat
   is not verified yet, it pauses the graph with interrupt() to ask for those
   details, checks them with find_customer(), and asks again until one matches.

What the customer types to verify is never added to the conversation, so their
email or phone number is not sent to the model.
"""

import re

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.types import interrupt

from music_support.db import run_query

ASK_FOR_IDENTITY = (
    "Before I can help, I need to verify who you are. "
    "Please enter your customer ID, the email on your account, or your phone number."
)
TRY_AGAIN = (
    "Sorry, I couldn't find a matching account. "
    "Please check and enter your customer ID, email or phone number again."
)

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


def verify_node(state: dict) -> dict:
    """Graph step: make sure the chat is verified before the supervisor runs.

    Already verified: does nothing. Otherwise it interrupts with a question,
    and the app resumes the graph with the customer's reply. Each failed reply
    asks again. On a match it returns the verified customer for the state, plus
    a system message so the agents know who they're talking to.
    """
    if state.get("is_verified") and state.get("customer_id") is not None:
        return {}

    question = ASK_FOR_IDENTITY
    while True:
        reply = interrupt({"type": "verify", "message": question})
        customer = find_customer(str(reply))
        if customer:
            break
        question = TRY_AGAIN

    name = f"{customer['first_name']} {customer['last_name']}"
    note = (
        f"Verified customer: {name} (customer ID {customer['customer_id']}). "
        "The account tools already know this customer. Never ask for or use an ID, "
        "email or phone number from the conversation."
    )
    return {
        "customer_id": customer["customer_id"],
        "is_verified": True,
        "customer_name": name,
        "just_verified": True,
        "messages": [SystemMessage(note)],
    }


def greet_node(state: dict) -> dict:
    """Graph step after the assistant: on the turn verification succeeds, open the
    reply with a short confirmation. Plain code, so it is always there and never reworded.

    The reply is replaced in place (same message id), so the conversation still has
    one answer, now starting with the greeting.
    """
    if not state.get("just_verified"):
        return {}
    last = state["messages"][-1]
    first_name = (state.get("customer_name") or "").split(" ")[0] or "there"
    greeting = f"Thanks {first_name}, you're verified. "
    greeted = AIMessage(content=greeting + str(last.content), id=last.id, name=getattr(last, "name", None))
    return {"messages": [greeted], "just_verified": False}
