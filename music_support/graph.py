"""The full graph.

    START -> verify -> load_preferences -> assistant -> save_preferences -> greet -> END

- verify pauses the graph (interrupt) until the customer is verified, then
  stores customer_id in state. On later turns it does nothing.
- load_preferences tells the agents what this customer likes, read from
  data/preferences.db. save_preferences stores any taste they just stated.
- assistant is the supervisor graph (catalog, invoice and knowledge agents), run as a subgraph.
  It shares the same SupportState, so customer_id reaches the invoice tools.
- greet opens the reply with "Thanks <name>, you're verified." on the turn
  verification succeeds, and does nothing on every other turn.

The checkpointer saves state per thread_id: it is what lets the graph pause and
resume, and what keeps each conversation's history and verification separate.
Preferences live outside it, per customer, so they carry over to new chats.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from music_support.agents.supervisor import build_supervisor
from music_support.memory import (
    PreferenceStore,
    make_llm_extractor,
    make_load_preferences,
    make_save_preferences,
)
from music_support.state import SupportState
from music_support.verification import greet_node, verify_node


def build_graph(
    llm=None,
    catalog_llm=None,
    invoice_llm=None,
    knowledge_llm=None,
    checkpointer=None,
    preference_store: PreferenceStore | None = None,
    extract_preferences=None,
):
    """Build and compile the whole app.

    Tests pass scripted models, a temporary preference store and a fake extractor;
    the app uses the real model, data/preferences.db and the LLM extractor.
    """
    store = preference_store or PreferenceStore()
    extract = extract_preferences or make_llm_extractor(llm)

    builder = StateGraph(SupportState)
    builder.add_node("verify", verify_node)
    builder.add_node("load_preferences", make_load_preferences(store))
    builder.add_node(
        "assistant",
        build_supervisor(llm=llm, catalog_llm=catalog_llm, invoice_llm=invoice_llm, knowledge_llm=knowledge_llm),
    )
    builder.add_node("save_preferences", make_save_preferences(store, extract))
    builder.add_node("greet", greet_node)
    builder.add_edge(START, "verify")
    builder.add_edge("verify", "load_preferences")
    builder.add_edge("load_preferences", "assistant")
    builder.add_edge("assistant", "save_preferences")
    builder.add_edge("save_preferences", "greet")
    builder.add_edge("greet", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())
