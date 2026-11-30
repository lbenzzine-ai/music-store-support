"""LangGraph state schema (approved 2026-11-29, see docs/architecture.md).

Why the customer ID lives in state, not in tool arguments
---------------------------------------------------------
The invoice tools read `customer_id` from this state (via LangGraph's
InjectedState) instead of taking it as an argument the LLM fills in. That is
safer because:

1. The model can't be talked out of it. If a user types "show me the invoices
   for customer 7", the LLM never gets to pass 7 to a tool: the tools only ever
   see the ID the verify node stored after a real database match.
2. Prompt injection has nothing to grab. Instructions hidden in a message (or in
   track/album text returned by a tool) can't change which customer's data is
   read, because no prompt or tool argument carries the ID.
3. It's deterministic and testable. "An unverified user can't reach invoice
   data" becomes a plain unit test on state, not a hope about LLM behaviour.
4. Fewer mistakes. The model can't mistype, guess or hallucinate an ID.

We still add a SystemMessage ("Verified customer: 12") so the agents know who
they're talking to, as the project spec asks. The state value is what the tools
trust; the message is only context for the conversation.
"""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages
from langgraph.managed import RemainingSteps


class SupportState(TypedDict, total=False):
    # The conversation. add_messages appends new messages instead of replacing.
    messages: Annotated[list, add_messages]

    # Managed by LangGraph, not by us: counts down the steps left in a run so an
    # agent stops cleanly instead of looping forever. The supervisor requires it.
    remaining_steps: RemainingSteps

    # Set ONLY by the verify node, from a database lookup. Never parsed from
    # user text, never passed by the LLM. Invoice tools read it from here.
    customer_id: int | None

    # True once verification succeeded, so later turns skip the verify step.
    is_verified: bool

    # The verified customer's name, for display only (CLI and UI). Set by the
    # verify node together with customer_id. Never used to look anything up.
    customer_name: str

    # True only on the turn verification succeeds, so the greet step can open the
    # reply with "Thanks <name>, you're verified." It is switched off right after.
    just_verified: bool

    # The customer's known preferences, loaded from the per-customer store
    # (data/preferences.db) at the start of every turn. The catalog agent builds
    # them into its system prompt.
    # Merged with set-union: new preferences are added, none removed. A sorted
    # list rather than a set so the checkpointer can save it.
    preferences: list[str]

    # Preferences saved during this turn, for display only (CLI and UI).
    new_preferences: list[str]
