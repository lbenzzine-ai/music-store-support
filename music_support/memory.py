"""Preference memory: long-term, per customer, never overwritten.

Three parts:

1. PreferenceStore: a small SQLite file (data/preferences.db, git-ignored) that
   keeps each customer's preferences across chats and app restarts. Every query
   uses bound parameters, like the rest of the project.
2. Extraction: a cheap model call with a Pydantic-structured answer decides
   whether the customer stated THEIR OWN musical taste, and which genres or
   artists. Questions ("Do you have jazz?") and other people's taste ("My sister
   loves...") are not preferences.
3. Two graph steps: load_preferences (before the assistant) puts the customer's
   saved preferences in state, where the catalog agent builds them into its
   system prompt; save_preferences (after the reply) stores anything new.

Merging is a case-insensitive set-union: new preferences are added and nothing
is ever removed or replaced.
"""

import sqlite3
from collections.abc import Callable, Iterable
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "preferences.db"


# ---- merging -------------------------------------------------------------


def merge_preferences(existing: Iterable[str], new: Iterable[str]) -> set[str]:
    """Set-union merge: keep every existing preference, add new ones.

    Case-insensitive, so "Jazz" and "jazz" count once (the first spelling is kept).
    """
    merged = {p.strip() for p in existing if p and p.strip()}
    seen = {p.lower() for p in merged}
    for p in new:
        p = (p or "").strip()
        if p and p.lower() not in seen:
            merged.add(p)
            seen.add(p.lower())
    return merged


# ---- storage -------------------------------------------------------------


class PreferenceStore:
    """Per-customer preferences in a SQLite file. Adds only; never deletes."""

    def __init__(self, path: Path = DEFAULT_DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preferences (
                    customer_id INTEGER NOT NULL,
                    preference  TEXT    NOT NULL,
                    key         TEXT    NOT NULL,
                    added_at    TEXT    NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY (customer_id, key)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def get(self, customer_id: int) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT preference FROM preferences WHERE customer_id = ? ORDER BY added_at, preference",
                (customer_id,),
            ).fetchall()
        return {r[0] for r in rows}

    def add(self, customer_id: int, preferences: Iterable[str]) -> set[str]:
        """Merge new preferences into the customer's set and return the full set."""
        merged = merge_preferences(self.get(customer_id), preferences)
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO preferences (customer_id, preference, key) VALUES (?, ?, ?)",
                [(customer_id, p, p.lower()) for p in merged],
            )
        return self.get(customer_id)


# ---- extraction ----------------------------------------------------------


class PreferenceExtraction(BaseModel):
    """The model's structured answer about one customer message."""

    states_own_preference: bool = Field(
        description="True only if the customer says what THEY like (e.g. 'I love X', 'X is my favourite', "
        "'I listen to X all the time', 'I prefer X'). False for questions, requests, other people's "
        "taste, purchases, popularity questions or dislikes."
    )
    preferences: list[str] = Field(
        default_factory=list,
        description="The genres or artists the customer says they like, as short names "
        "(e.g. 'jazz', 'Miles Davis'). Empty when states_own_preference is false.",
    )


EXTRACTION_PROMPT = """\
You read one message from a music store customer and decide whether they told us
their OWN musical taste. Only clear statements of liking count.

Counts as a preference:
- "I'm a big fan of reggae" -> ["reggae"]
- "Ella Fitzgerald is the best, I play her every day" -> ["Ella Fitzgerald"]
- "Got anything by Nirvana? I'm obsessed with them" -> ["Nirvana"]

Not a preference (return states_own_preference=false and an empty list):
- questions or requests: "Do you have any reggae?", "Who sings Hallelujah?"
- someone else's taste: "My dad likes Elvis"
- purchases or account questions: "What did I buy last week?"
- popularity or comparisons: "Is pop more popular than rock?"
- dislikes: "I can't stand country"
"""

Extractor = Callable[[str], list[str]]


def make_llm_extractor(llm=None) -> Extractor:
    """Build the real extractor: one structured model call per customer message."""
    from music_support.config import get_llm

    structured = (llm or get_llm()).with_structured_output(PreferenceExtraction)

    def extract(text: str) -> list[str]:
        result = structured.invoke([SystemMessage(EXTRACTION_PROMPT), HumanMessage(text)])
        return list(result.preferences) if result.states_own_preference else []

    return extract


# ---- graph steps ---------------------------------------------------------


def _last_customer_text(state: dict) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def make_load_preferences(store: PreferenceStore):
    """Graph step before the assistant: put the customer's saved preferences in state.

    The catalog agent builds them into its system prompt on every turn (see
    agents/catalog_agent.py), so nothing is added to the conversation itself.
    """

    def load_preferences(state: dict) -> dict:
        if not state.get("is_verified") or state.get("customer_id") is None:
            return {"new_preferences": []}
        saved = sorted(store.get(state["customer_id"]), key=str.lower)
        return {"preferences": saved, "new_preferences": []}

    return load_preferences


def make_save_preferences(store: PreferenceStore, extract: Extractor):
    """Graph step after the reply: store any preference the customer just stated."""

    def save_preferences(state: dict) -> dict:
        if not state.get("is_verified") or state.get("customer_id") is None:
            return {}
        text = _last_customer_text(state)
        found = extract(text) if text else []
        if not found:
            return {}
        before = store.get(state["customer_id"])
        after = store.add(state["customer_id"], found)
        before_keys = {p.lower() for p in before}
        return {"new_preferences": sorted((p for p in after if p.lower() not in before_keys), key=str.lower)}

    return save_preferences
