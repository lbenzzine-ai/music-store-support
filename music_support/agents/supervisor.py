"""Supervisor: the front desk that routes each question to the right specialist.

The supervisor is an LLM with no database tools. Its only tools are handoffs
(transfer_to_catalog_agent, transfer_to_invoice_agent, transfer_to_knowledge_agent)
that langgraph-supervisor creates. A specialist runs its own tool loop, then control returns here.

The graph's state is SupportState, so customer_id and is_verified flow through
to the invoice agent's tools unchanged. The supervisor never reads or sets them.
"""

import json
import logging
import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import START, StateGraph
from langgraph_supervisor import create_supervisor

from music_support.agents.catalog_agent import build_catalog_agent
from music_support.agents.invoice_agent import build_invoice_agent
from music_support.agents.knowledge_agent import build_knowledge_agent
from music_support.config import get_llm
from music_support.state import SupportState
from music_support.tools.catalog import get_best_selling_albums

SUPERVISOR_PROMPT = """\
You are the front desk of a digital music store. You do not look anything up
yourself: you hand each question to the right specialist and relay the answer.

How to handle EVERY customer message (most important):
0. Earlier messages in the conversation are already answered, even when the
   answer came straight from a specialist. Answer ONLY the latest customer
   message; never repeat or re-answer an earlier question.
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


# The customer's own account: the part of a question only the invoice agent can answer.
# Narrower than ACCOUNT on purpose: "I love blues" says "I" but is not an account question.
ACCOUNT_QUESTION = re.compile(
    r"\b(invoices?|receipts?|bought|purchas\w*|spent|support rep|my rep|sales rep)\b",
    re.IGNORECASE,
)


# The customer asking what we know about their own taste. Their saved preferences are in
# the catalog agent's prompt, not the supervisor's, so this goes straight to the catalog
# agent. (The supervisor once answered "I don't have access to your preferences".)
MY_TASTE = re.compile(
    r"\b(what (?:music|kind of music|genres?|artists?|bands?) (?:do you know )?(?:do )?i (?:like|love|enjoy)"
    r"|(?:know|remember) what i (?:like|love|enjoy)"
    r"|my (?:music(?:al)? )?(?:tastes?|preferences?|favou?rites?))\b",
    re.IGNORECASE,
)


# The customer telling us what they like. The supervisor sometimes answered "I can only
# help with..." (demo check, Dec 20); the catalog agent thanks them and suggests tracks.
MY_LIKES = re.compile(
    r"^\s*(?:i\s+(?:really\s+|also\s+)?(?:love|like|enjoy|adore|dig|prefer)\b"
    r"|i(?:'m|\s+am)\s+(?:really\s+)?(?:into|a\s+(?:big\s+|huge\s+)?fan\s+of)\b"
    r"|my\s+favou?rite\s+(?:artist|band|genre|singer|album)s?\s+(?:is|are)\b)",
    re.IGNORECASE,
)


def is_preference_statement(text: str) -> bool:
    """'I love blues and Led Zeppelin': a statement of taste, with no account or background part."""
    return bool(MY_LIKES.search(text)) and not ACCOUNT_QUESTION.search(text) and not BACKGROUND.search(text)


# An open request for picks with nothing else in it: "Recommend something". Through the
# supervisor, the reply sometimes dropped the saved preferences (scenario check, Dec 20);
# the catalog agent is the one given them, so it answers directly.
OPEN_RECOMMEND = re.compile(
    r"^\s*(?:(?:can|could|would) you\s+|please\s+)?"
    r"(?:(?:recommend|suggest)\s+(?:me\s+)?(?:something|anything|some\s+(?:music|songs|tracks)|music)"
    r"(?:\s+(?:good|new|for\s+me|i(?:'d|\s+would|\s+might)\s+(?:like|enjoy)))*"
    r"|what\s+should\s+i\s+listen\s+to(?:\s+next)?"
    r"|(?:any|got\s+any)\s+recommendations(?:\s+for\s+me)?)"
    r"\s*(?:please)?\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def is_open_recommendation(text: str) -> bool:
    """'Recommend something': picks with no genre, artist or other question attached."""
    return bool(OPEN_RECOMMEND.match(text))


def is_my_taste_question(text: str) -> bool:
    """'What music do you know I like?': about the customer's saved preferences only."""
    return bool(MY_TASTE.search(text)) and not ACCOUNT_QUESTION.search(text)


def is_popularity_only(text: str) -> bool:
    """A plain popularity question with no account or background part."""
    return bool(POPULARITY.search(text)) and not _has_account_part(text) and not BACKGROUND.search(text)


# A store item: "track ID 1", "album 5", "the song Paranoid". "Tell me about track ID 1"
# is a catalog lookup, not background (it once went to the knowledge agent, which wrote
# about a different song). Only an explicit "Wikipedia" keeps such a question here.
CATALOG_ITEM = re.compile(r"\b(?:tracks?|albums?|songs?|playlists?)\b", re.IGNORECASE)
ITEM_NUMBER = re.compile(r"\b(?:tracks?|albums?|songs?)\s*(?:id|#|no\.?|number)?\s*\d+|\bid\s*\d+", re.IGNORECASE)


def is_background_only(text: str) -> bool:
    """A plain background question (history, members, origins) with no account or store part."""
    if ITEM_NUMBER.search(text):
        return False
    if CATALOG_ITEM.search(text) and "wikipedia" not in text.lower():
        return False
    return (
        bool(BACKGROUND.search(text))
        and not _has_account_part(text)
        and not STORE.search(text)
        and not POPULARITY.search(text)
    )


def pick_route(text: str) -> str:
    if is_my_taste_question(text) or is_preference_statement(text) or is_open_recommendation(text):
        return "catalog_agent"
    if is_popularity_only(text):
        return "catalog_agent"
    if is_background_only(text):
        return "knowledge_agent"
    return "supervisor_team"


# "track 1" / "song #2" / "track number 3", but not "track ID 1"
TRACK_NUMBER = re.compile(r"\b(?:track|song)\s*(?:#|no\.?|number)?\s*(\d{1,4})\b", re.IGNORECASE)
ID_WORD = re.compile(r"\b(?:id|trackid)\b", re.IGNORECASE)
LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.+)$", re.MULTILINE)


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def ambiguous_track_question(state: dict) -> str | None:
    """If "track N" could mean track ID N or the Nth item of the previous answer's list,
    return the question to ask instead of guessing; otherwise None.

    This is decided in code rather than left to the prompt: with the rule only in the
    prompt, the model still read "track 1" as track ID 1 (docs/grounding-check.md).
    """
    messages = state.get("messages", [])
    latest = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)), None)
    if latest is None:
        return None
    text = str(messages[latest].content)
    match = TRACK_NUMBER.search(text)
    if not match or ID_WORD.search(text):
        return None
    previous = next((m for m in reversed(messages[:latest]) if isinstance(m, AIMessage) and m.content), None)
    if previous is None:
        return None
    items = LIST_ITEM.findall(str(previous.content))
    n = int(match.group(1))
    if not 1 <= n <= len(items):
        return None  # no list item with that number, so it can only be the ID
    item = re.sub(r"[*_`]", "", items[n - 1]).strip()
    item = item if len(item) <= 80 else item[:79] + "…"
    return (
        f"Just to check: do you mean **track ID {n}** in the store's catalog, "
        f"or **the {_ordinal(n)} song in my last answer** ({item})?"
    )


def clarify_node(state: dict) -> dict:
    return {"messages": [AIMessage(content=ambiguous_track_question(state))]}


def route(state: dict) -> str:
    if ambiguous_track_question(state):
        return "clarify"
    return pick_route(_latest_customer_text(state))


TOP_N = re.compile(r"\b(?:top|best)\s+(\d{1,2})\b", re.IGNORECASE)


def best_seller_args(text: str) -> dict:
    """Arguments for get_best_selling_albums from a popularity question:
    a genre if the question names one ("best-selling jazz albums") and "top N"."""
    from music_support.db import run_query

    args: dict = {"limit": 5}
    count = TOP_N.search(text)
    if count:
        args["limit"] = max(1, min(int(count.group(1)), 25))
    lowered = text.lower()
    genres = sorted((row["Name"] for row in run_query("SELECT Name FROM Genre")), key=len, reverse=True)
    for genre in genres:
        if re.search(rf"\b{re.escape(genre.lower())}\b", lowered):
            args["genre"] = genre
            break
    return args


def _front_desk_reply(message: AIMessage) -> AIMessage:
    """Label a shortcut route's answer as the front desk's own reply.

    In the history, an answer named after a specialist looks to the supervisor like a
    specialist's note it never passed on, so on the next question it relayed it again
    ("I have answers for both parts": the old question plus the new one).
    """
    return message.model_copy(update={"name": "supervisor"})


def make_direct_node(agent):
    """Run one specialist directly (a shortcut route) and keep only its final answer."""

    def direct(state: dict, config) -> dict:
        answer = agent.invoke(state, config=config)
        return {"messages": [_front_desk_reply(answer["messages"][-1])]}

    return direct


def make_popularity_node(catalog_agent):
    """Popularity questions: run the best-sellers lookup in code, then let the catalog agent
    write the answer from it. Left to the model, it sometimes offered to look ("Would you
    like me to…?") instead of looking (docs/routing-check.md, Dec 6)."""

    def popularity(state: dict, config) -> dict:
        if not POPULARITY.search(_latest_customer_text(state)):
            # Routed here for another reason (a question about the customer's own taste):
            # the catalog agent answers it from the preferences in its prompt.
            answer = catalog_agent.invoke(state, config=config)
            return {"messages": [_front_desk_reply(answer["messages"][-1])]}
        args = best_seller_args(_latest_customer_text(state))
        call_id = f"call_bestsellers_{uuid.uuid4().hex[:8]}"
        result = get_best_selling_albums.invoke(args, config=config)
        looked_up = [
            AIMessage(content="", tool_calls=[{"name": "get_best_selling_albums", "args": args, "id": call_id}]),
            ToolMessage(content=json.dumps(result), tool_call_id=call_id, name="get_best_selling_albums"),
        ]
        answer = catalog_agent.invoke({**state, "messages": list(state["messages"]) + looked_up}, config=config)
        return {"messages": [_front_desk_reply(answer["messages"][-1])]}

    return popularity


def _latest_customer_text(state: dict) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


ANSWER_EVERY_PART = (
    "The customer's latest message includes a question about their own account "
    "(invoices, purchases or support rep), and invoice_agent has not been asked. "
    "Hand that part to invoice_agent now, then reply with the complete answer to every "
    "part of the message. Never say you can't provide account information."
)


def _invoice_agent_consulted(messages: list) -> bool:
    for m in messages:
        if getattr(m, "name", None) == "invoice_agent":
            return True
        if any(call.get("name") == "transfer_to_invoice_agent" for call in getattr(m, "tool_calls", None) or []):
            return True
    return False


TRANSCRIPT_LIMIT = 1500  # characters kept per earlier message in the background note


def team_input(messages: list) -> list:
    """What the supervisor team sees: the verification note(s), ONE background note with the
    conversation so far, and only the latest customer message.

    The supervisor splits the customer's messages into parts. Given the whole history, it
    sometimes re-answered an earlier question ("I have two answers for you: 1. Based on your
    preferences..."), even with the earlier answer relabelled and a prompt rule against it
    (scenario check, Dec 20). With one customer message in front of it, there is nothing
    else to answer; the note keeps follow-ups ("the first song") understandable.
    """
    latest = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=None)
    if latest is None:
        return list(messages)
    notes = [m for m in messages[:latest] if isinstance(m, SystemMessage)]
    lines = []
    for m in messages[:latest]:
        text = str(m.content).strip()
        if not text:
            continue
        if isinstance(m, HumanMessage):
            lines.append(f"Customer: {text[:TRANSCRIPT_LIMIT]}")
        elif isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            lines.append(f"Assistant: {text[:TRANSCRIPT_LIMIT]}")
    if lines:
        notes.append(
            SystemMessage(
                content="Conversation so far (already answered; for context only, never answer it again):\n"
                + "\n".join(lines),
                id=f"conversation-so-far-{uuid.uuid4().hex[:8]}",
            )
        )
    return notes + [messages[latest]]


def make_team_node(team):
    """Run the supervisor team; if the message asks about the customer's account and the
    supervisor never handed that part to the invoice agent, run it once more and tell it to.

    In testing, "Recommend some jazz, and who is my support rep?" usually works, but once the
    supervisor answered the support-rep part itself ("I can't provide that information").
    A prompt rule already asked it to hand off every part; this check makes it reliable.
    """

    def supervisor_team(state: dict, config) -> dict:
        given = team_input(list(state.get("messages", [])))
        result = team.invoke({**state, "messages": given}, config=config)
        new_messages = result["messages"][len(given) :]
        asked = ACCOUNT_QUESTION.search(_latest_customer_text(state))
        if asked and state.get("is_verified") and not _invoice_agent_consulted(new_messages):
            nudge = SystemMessage(content=ANSWER_EVERY_PART, id=f"answer-every-part-{uuid.uuid4().hex[:8]}")
            retry = team.invoke({**state, "messages": given + [nudge]}, config=config)
            new_messages = retry["messages"][len(given) + 1 :]
        # Only this turn's new messages go back into the conversation; the background note
        # and any one-off instruction stay out of it.
        return {"messages": new_messages}

    return supervisor_team


def build_supervisor(llm=None, catalog_llm=None, invoice_llm=None, knowledge_llm=None, checkpointer=None):
    """Build and compile the routing graph:

        START -> ambiguous "track N"? -> clarify      (asks which one; no model call)
                 their own taste,  -> catalog_agent      (it has the saved preferences)
                 or what they like?
                 popularity only?  -> catalog_agent      (pattern match; best-sellers
                                      looked up in code, the agent writes the answer)
                 background only?  -> knowledge_agent    (pattern match)
                 otherwise         -> supervisor_team    (LLM supervisor +
                                      catalog, invoice and knowledge agents; asked
                                      again if it skipped an account question)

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
    router.add_node("supervisor_team", make_team_node(team))
    router.add_node("catalog_agent", make_popularity_node(build_catalog_agent(catalog_llm or llm)))
    router.add_node("knowledge_agent", make_direct_node(build_knowledge_agent(knowledge_llm or llm)))
    router.add_node("clarify", clarify_node)
    router.add_conditional_edges(
        START,
        route,
        ["clarify", "catalog_agent", "knowledge_agent", "supervisor_team"],
    )
    return router.compile(checkpointer=checkpointer)
