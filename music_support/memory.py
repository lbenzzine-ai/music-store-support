"""Preference memory, scoped per customer.

TODO (week 2, Sun): use a Pydantic model + the LLM to decide whether a message
states a preference ("I love jazz") or just asks a question ("Do you have jazz?").
"""


def merge_preferences(existing: set[str], new: set[str]) -> set[str]:
    """Set-union merge: add new preferences, never drop existing ones."""
    return set(existing) | set(new)
