"""Identity verification node with a human-in-the-loop interrupt.

TODO (week 2, Sat):
- pause the graph and ask for customer ID, email or phone
- look the customer up in the DB (normalized phone, case-insensitive email)
- on success, store customer_id in state and add a SystemMessage with it
"""

import re


def normalize_phone(phone: str) -> str:
    """Keep digits only, so '+1 (555) 123-4567' and '15551234567' match."""
    return re.sub(r"\D", "", phone or "")


def normalize_email(email: str) -> str:
    """Trim and lowercase, so 'Luis@Example.com ' matches 'luis@example.com'."""
    return (email or "").strip().lower()
