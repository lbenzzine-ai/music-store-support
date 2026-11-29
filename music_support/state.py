"""LangGraph state schema.

TODO (week 1, Thu–Fri): finalise these fields when you approve the architecture.
"""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class SupportState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    customer_id: int | None  # set ONLY by the verification node, from a DB lookup
    is_verified: bool
    preferences: set[str]  # merged with set-union, never overwritten
