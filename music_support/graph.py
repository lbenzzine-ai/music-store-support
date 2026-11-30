"""The full graph: verify -> assistant (supervisor + catalog agent + invoice agent).

    START -> verify -> assistant -> END

- verify pauses the graph (interrupt) until the customer is verified, then
  stores customer_id in state. On later turns it does nothing.
- assistant is the supervisor graph from agents/supervisor.py, run as a subgraph.
  It shares the same SupportState, so customer_id reaches the invoice tools.

The checkpointer saves state per thread_id: it is what lets the graph pause and
resume, and what keeps each conversation's history and verification separate.
Preference memory slots in around the assistant later in week 2.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from music_support.agents.supervisor import build_supervisor
from music_support.state import SupportState
from music_support.verification import verify_node


def build_graph(llm=None, catalog_llm=None, invoice_llm=None, checkpointer=None):
    """Build and compile the whole app. Tests pass scripted models for each llm."""
    builder = StateGraph(SupportState)
    builder.add_node("verify", verify_node)
    builder.add_node("assistant", build_supervisor(llm=llm, catalog_llm=catalog_llm, invoice_llm=invoice_llm))
    builder.add_edge(START, "verify")
    builder.add_edge("verify", "assistant")
    builder.add_edge("assistant", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())
