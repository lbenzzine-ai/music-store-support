"""Invoice agent: a ReAct agent over the 4 invoice tools.

Its state carries customer_id and is_verified, which LangGraph injects into the
tools. The model never sees or sets the customer ID itself.
"""

from langgraph.prebuilt import create_react_agent
from langgraph.prebuilt.chat_agent_executor import AgentState

from music_support.agents.prompts import GROUNDING_RULES
from music_support.config import get_llm
from music_support.tools.invoice import INVOICE_TOOLS

INVOICE_PROMPT = f"""\
You are the account assistant for a digital music store.
You help a verified customer with their invoices, purchases and support rep.

{GROUNDING_RULES}
- The tools already know which customer is verified. Never ask for, accept or
  use a customer ID, email or name from the conversation to look up accounts.
- If a tool returns "error": "not_verified", tell the customer they need to
  verify their identity first.
- For invoice totals, quote "invoice_total" or "total" exactly. Never add up
  prices yourself.
- Whenever you mention an invoice, include its invoice number, date and total,
  e.g. "Invoice #382 on 2025-08-07 for $8.91". Always write amounts with a $ sign.
"""


class InvoiceAgentState(AgentState):
    customer_id: int | None
    is_verified: bool


def build_invoice_agent(llm=None):
    """Build the invoice agent. Pass `llm` to use a different model (e.g. in tests)."""
    return create_react_agent(
        model=llm or get_llm(),
        tools=INVOICE_TOOLS,
        prompt=INVOICE_PROMPT,
        state_schema=InvoiceAgentState,
        name="invoice_agent",
    )
