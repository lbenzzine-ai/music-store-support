"""Supervisor: the front desk that routes each question to the right specialist.

The supervisor is an LLM with no database tools. Its only tools are handoffs
(transfer_to_catalog_agent, transfer_to_invoice_agent, transfer_to_knowledge_agent)
that langgraph-supervisor creates. A specialist runs its own tool loop, then control returns here.

The graph's state is SupportState, so customer_id and is_verified flow through
to the invoice agent's tools unchanged. The supervisor never reads or sets them.
"""

import logging
import re

from langchain_core.messages import HumanMessage
from langgraph.graph import START, StateGraph
from langgraph_supervisor import create_supervisor

from music_support.agents.catalog_agent import build_catalog_agent
from music_support.agents.invoice_agent import build_invoice_agent
from music_support.agents.knowledge_agent import build_knowledge_agent
from music_support.config import get_llm
from music_support.state import SupportState

SUPERVISOR_PROMPT = """\
You are the front desk of a digital music store. You do not look anything up
yourself: you hand each question to the right specialist and relay the answer.

How to handle EVERY customer message (most important):
1. Split the latest message into its parts. "Recommend some jazz, and who is my
   support rep?" has TWO parts: a music part and an account part.
2. Hand each part to its specialist, one after the other (music and popularity
   -> catalog, account -> invoice, background -> knowledge). Popularity
   includes "most listened to": the catalog agent answers it from sales. After each specialist answers,
   go back to step 1's list and hand off the next unanswered part.
3. Only when EVERY part has an answer, write one final reply covering all parts.
   A reply that answers only the first part is wrong.

Routing rules:
- Music questions -> transfer_to_catalog_agent. This includes albums, artists,
  tracks, songs, genres, who sings or wrote a song, track length, price or
  other track details, and recommendations by genre or artist.
- Popularity questions ("most popular", "best-selling", "top albums", "most
  listened to", "most played") -> transfer_to_catalog_agent. It has no
  listening data, but it can answer with best-sellers from purchase records.
- Background questions about artists, bands or genres (history, biography,
  members, where they are from, influences, style, what they are known for)
  -> transfer_to_knowledge_agent. It answers from Wikipedia, not the store's
  catalog. "Tell me about Miles Davis" and "Where are Iron Maiden from?" are
  background questions; "What albums do you have by Miles Davis?" and "Who sings
  Paranoid?" are catalog questions about what the store sells.
- Background AND store content in one question ("Tell me about AC/DC and which
  of their albums you have") -> transfer_to_knowledge_agent, then
  transfer_to_catalog_agent, then one combined reply.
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
- Greetings or "what can you do?" -> answer yourself in one or two sentences:
  you can help find music and answer questions about their purchases.
- Only these music questions need no transfer, because the store has no data
  for them: ratings, reviews, lyrics, concerts and tour dates. Popularity
  questions are NOT in this list, even "most listened to": always transfer
  those to the catalog agent. Answer yourself:
  say you don't have that information, then offer what you can do. Never name
  an album, artist or song for these.
- If you are unsure whether a music question can be answered, transfer it to
  the catalog agent. It answers only from the database and says when it finds
  nothing.
- Anything else (weather, news, coding, other shops, general knowledge not
  about music) ->
  answer yourself: politely say you can only help with this music store, in one
  sentence. Do not transfer.

When you relay an answer:
- Pass on the specialist's answer IN FULL. Every song, album, artist, invoice or
  line item it listed must appear in your reply, with the same details. Never
  replace a list with a summary like "here are some great recommendations".
- You may add one short sentence before or after, but not instead of the content.
- Repeat names, dates, prices and totals exactly as the specialist gave them.
- If the knowledge agent's answer contains "Source: Wikipedia, ..." lines, your
  reply MUST end with those same lines, copied word for word. Pass on its facts
  as given; never describe them instead ("I've provided information about...").
  Keep Wikipedia background clearly separate from what the store's catalog says.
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


# ---- deterministic pre-router ---------------------------------------------
# Some questions are clear-cut, yet the LLM supervisor kept mishandling them even
# with explicit rules (popularity answered with "no data"; "Who were the members
# of Led Zeppelin?" refused; an honest "I don't know" rewritten). Those are routed
# by simple patterns instead: predictable, testable, no model call. Everything
# else, including any mix of question types, goes to the LLM supervisor.

POPULARITY = re.compile(
    r"\b(most\s+(listened|played|popular|streamed|bought|sold)|best[- ]?sell\w*|"
    r"top\s+(\d+\s+)?(albums?|songs?|tracks?|artists?)|popular(ity)?)\b",
    re.IGNORECASE,
)
BACKGROUND = re.compile(
    r"\b(tell me about|who (is|are|was|were) (the )?members|members of|"
    r"where (is|are|was|were|did|do|does) .+ (from|formed|form|born)|known for|"
    r"history of|biography|according to wikipedia|influences?)\b",
    re.IGNORECASE,
)
ACCOUNT = re.compile(
    r"\b(i|i've|i'm|my|me|mine|invoice\w*|bought|purchas\w*|spent|rep)\b",
    re.IGNORECASE,
)
STORE = re.compile(
    r"\b(do you (have|sell|stock|carry)|you (have|sell)|sell|stock|price\w*|cost|buy|"
    r"in the store|your (store|catalog|shop))\b",
    re.IGNORECASE,
)


def _has_account_part(text: str) -> bool:
    """Account words, ignoring the "me" in the phrase "tell me"."""
    return bool(ACCOUNT.search(re.sub(r"\btell me\b", "", text, flags=re.IGNORECASE)))


def is_popularity_only(text: str) -> bool:
    """A plain popularity question with no account or background part."""
    return bool(POPULARITY.search(text)) and not _has_account_part(text) and not BACKGROUND.search(text)


def is_background_only(text: str) -> bool:
    """A plain background question (history, members, origins) with no account or store part."""
    return (
        bool(BACKGROUND.search(text))
        and not _has_account_part(text)
        and not STORE.search(text)
        and not POPULARITY.search(text)
    )


def pick_route(text: str) -> str:
    if is_popularity_only(text):
        return "catalog_agent"
    if is_background_only(text):
        return "knowledge_agent"
    return "supervisor_team"


def _latest_customer_text(state: dict) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def build_supervisor(llm=None, catalog_llm=None, invoice_llm=None, knowledge_llm=None, checkpointer=None):
    """Build and compile the routing graph:

        START -> popularity only?  -> catalog_agent      (pattern match)
                 background only?  -> knowledge_agent    (pattern match)
                 otherwise         -> supervisor_team    (LLM supervisor +
                                      catalog, invoice and knowledge agents)

    Each llm argument is optional; tests pass scripted models, the app uses the
    real model for all of them.
    """
    team = create_supervisor(
        agents=[
            build_catalog_agent(catalog_llm or llm),
            build_invoice_agent(invoice_llm or llm),
            build_knowledge_agent(knowledge_llm or llm),
        ],
        model=llm or get_llm(),
        prompt=SUPERVISOR_PROMPT,
        state_schema=SupportState,
        output_mode="last_message",
        supervisor_name="supervisor",
    ).compile()

    router = StateGraph(SupportState)
    router.add_node("supervisor_team", team)
    router.add_node("catalog_agent", build_catalog_agent(catalog_llm or llm))
    router.add_node("knowledge_agent", build_knowledge_agent(knowledge_llm or llm))
    router.add_conditional_edges(
        START,
        lambda state: pick_route(_latest_customer_text(state)),
        ["catalog_agent", "knowledge_agent", "supervisor_team"],
    )
    return router.compile(checkpointer=checkpointer)
