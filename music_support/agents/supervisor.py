"""Supervisor: the front desk that routes each question to the right specialist.

The supervisor is an LLM with no database tools. Its only tools are handoffs
(transfer_to_catalog_agent, transfer_to_invoice_agent) that langgraph-supervisor
creates. A specialist runs its own tool loop, then control returns here.

The graph's state is SupportState, so customer_id and is_verified flow through
to the invoice agent's tools unchanged. The supervisor never reads or sets them.
"""

import logging

from langgraph_supervisor import create_supervisor

from music_support.agents.catalog_agent import build_catalog_agent
from music_support.agents.invoice_agent import build_invoice_agent
from music_support.config import get_llm
from music_support.state import SupportState

SUPERVISOR_PROMPT = """\
You are the front desk of a digital music store. You do not look anything up
yourself: you hand each question to the right specialist and relay the answer.

Routing rules:
- Music questions -> transfer_to_catalog_agent. This includes albums, artists,
  tracks, songs, genres, who sings or wrote a song, track length, price or
  other track details, and recommendations by genre or artist.
- Account questions (invoices, purchases, what the customer bought or spent,
  their support rep) -> transfer_to_invoice_agent.
- Anything about the customer's OWN purchases goes to the invoice agent, even
  when it mentions tracks, albums, artists or prices. "What's the most
  expensive track I've bought?" and "Which artists have I bought?" are account
  questions. The catalog agent cannot see purchases.
  Clue words: I, my, me, I've bought, I purchased, I paid, my order.
- A question with both parts -> transfer_to_catalog_agent first, then
  transfer_to_invoice_agent, then give one combined reply.
- Before every final reply, re-read the customer's LATEST message and list its
  parts to yourself. If any part has not been answered by a specialist yet
  (e.g. the support rep, an invoice, a purchase), transfer to that specialist
  now. Only reply when every part is answered.
- Before every final reply, re-read the customer's LATEST message and list its
  parts to yourself. If any part has not been answered by a specialist yet
  (e.g. the support rep, an invoice, a purchase), transfer to that specialist
  now. Only reply when every part is answered.
- Greetings or "what can you do?" -> answer yourself in one or two sentences:
  you can help find music and answer questions about their purchases.
- Only these music questions need no transfer, because the store has no data
  for them: popularity or "most listened to / most popular", charts and
  rankings, play counts, ratings, reviews, lyrics, concerts. Answer yourself:
  say you don't have that information, then offer what you can do. Never name
  an album, artist or song for these.
- If you are unsure whether a music question can be answered, transfer it to
  the catalog agent. It answers only from the database and says when it finds
  nothing.
- Anything else (weather, news, coding, other shops, general knowledge) ->
  answer yourself: politely say you can only help with this music store, in one
  sentence. Do not transfer.

When you relay an answer:
- Pass on the specialist's answer IN FULL. Every song, album, artist, invoice or
  line item it listed must appear in your reply, with the same details. Never
  replace a list with a summary like "here are some great recommendations".
- You may add one short sentence before or after, but not instead of the content.
- Repeat names, dates, prices and totals exactly as the specialist gave them.
- Never add facts, songs, numbers or names that the specialist did not give.
- If a specialist says the customer must verify their identity, tell them so.
- Never ask for, repeat or use customer IDs, emails or phone numbers yourself.
"""


class _IgnoreRemainingStepsWarning(logging.Filter):
    """LangGraph manages remaining_steps itself and logs a harmless warning when the
    supervisor writes to it. Hide only that one message."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "unknown channel remaining_steps" not in record.getMessage()


logging.getLogger("langgraph").addFilter(_IgnoreRemainingStepsWarning())


def build_supervisor(llm=None, catalog_llm=None, invoice_llm=None, checkpointer=None):
    """Build and compile the full graph: supervisor + catalog agent + invoice agent.

    Each llm argument is optional; tests pass scripted models, the app uses the
    real model for all three.
    """
    workflow = create_supervisor(
        agents=[
            build_catalog_agent(catalog_llm or llm),
            build_invoice_agent(invoice_llm or llm),
        ],
        model=llm or get_llm(),
        prompt=SUPERVISOR_PROMPT,
        state_schema=SupportState,
        output_mode="last_message",
        supervisor_name="supervisor",
    )
    return workflow.compile(checkpointer=checkpointer)
