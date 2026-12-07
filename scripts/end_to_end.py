"""End-to-end check: three customer journeys through the whole app, real model.

Run:  python scripts/end_to_end.py
Cost: roughly 40-60 model calls on gpt-4o-mini, a couple of cents.

Journeys:
  A. Luís: wrong details, then verified; invoice, preference, catalog, mixed and
     off-topic questions.
  B. "Restart": a brand-new app that reads the same preference file. Luís starts a
     new chat and his preferences are remembered.
  C. François: a different customer sees only his own data and none of Luís's tastes.

Each step is checked automatically. Results go to docs/end-to-end.md.
A temporary preference file is used, so data/preferences.db is never touched.
"""

import re
import sys
import tempfile
import uuid
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402

from music_support.config import OPENAI_MODEL, require_api_key  # noqa: E402
from music_support.graph import build_graph  # noqa: E402
from music_support.memory import PreferenceStore  # noqa: E402
from music_support.tracing import CallTracker  # noqa: E402
from music_support.verification import ASK_FOR_IDENTITY, TRY_AGAIN  # noqa: E402

# Luís's invoice numbers. Amounts are not used: François also has an $8.91 invoice (#165).
LUIS_INVOICES = {98, 121, 143, 195, 316, 327, 382}
INVOICE_REF = re.compile(r"(?:#|invoice\s*(?:id|number|no\.?|#)?\s*:?\s*)(\d+)", re.IGNORECASE)


def invoice_numbers(text: str) -> set[int]:
    """Invoice numbers referenced in a reply ("#382", "Invoice 382", "Invoice ID: 382").
    Plain amounts like $3.98 are ignored."""
    return {int(n) for n in INVOICE_REF.findall(text)}


class Journey:
    """One customer's chat: sends messages or verification replies and records each step."""

    def __init__(self, name: str, graph, tracker: CallTracker, rows: list):
        self.name, self.graph, self.tracker, self.rows = name, graph, tracker, rows
        self.config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [tracker]}

    def step(self, said: str, expected: str, checks, *, resume: bool = False):
        self.tracker.new_turn()
        payload = Command(resume=said) if resume else {"messages": [HumanMessage(said)]}
        result = self.graph.invoke(payload, self.config)
        interrupts = result.get("__interrupt__")
        reply = interrupts[0].value["message"] if interrupts else str(result["messages"][-1].content)
        ctx = {
            "reply": reply,
            "lower": reply.lower(),
            "asked": interrupts[0].value["message"] if interrupts else None,
            "state": result,
            "agents": set(self.tracker.turn_agents),
            "tools": " ".join(self.tracker.turn_tools).lower(),
        }
        failed = [label for label, ok in checks if not ok(ctx)]
        self.rows.append(
            {
                "journey": self.name,
                "said": said,
                "expected": expected,
                "reply": reply,
                "agents": ", ".join(sorted(self.tracker.turn_agents)) or "none",
                "tools": ", ".join(t.split("(")[0] for t in self.tracker.turn_tools) or "none",
                "passed": not failed,
                "failed": failed,
            }
        )
        mark = "PASS" if not failed else "FAIL"
        print(f"{mark}  [{self.name}] {said}")
        for label in failed:
            print(f"        ✗ {label}")
        return ctx


def one_line(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main() -> None:
    require_api_key()
    pref_file = Path(tempfile.mkdtemp()) / "preferences.db"
    tracker = CallTracker(default_agent="supervisor")
    rows: list = []

    # ---- Journey A: Luís -------------------------------------------------
    app = build_graph(preference_store=PreferenceStore(pref_file))
    a = Journey("A · Luís", app, tracker, rows)
    a.step(
        "What was my last invoice?",
        "Asks to verify; nothing answered yet",
        [("asks for identity", lambda c: c["asked"] == ASK_FOR_IDENTITY)],
    )
    a.step(
        "nobody@example.com",
        "Says no match and asks again",
        [("asks again", lambda c: c["asked"] == TRY_AGAIN)],
        resume=True,
    )
    a.step(
        "LuisG@Embraer.com.br",
        "Verified; greets Luís; answers the original question: #382, $8.91",
        [
            ("verified as customer 1", lambda c: c["state"].get("customer_id") == 1),
            ("greets Luís", lambda c: c["reply"].startswith("Thanks Luís")),
            ("invoice 382", lambda c: "382" in c["reply"]),
            ("total $8.91", lambda c: "8.91" in c["reply"]),
            ("used the invoice agent", lambda c: "invoice_agent" in c["agents"]),
        ],
        resume=True,
    )
    a.step(
        "I love blues and I'm a big Led Zeppelin fan",
        "Remembers blues and Led Zeppelin",
        [
            ("saved blues", lambda c: any("blues" in p.lower() for p in c["state"].get("new_preferences", []))),
            (
                "saved Led Zeppelin",
                lambda c: any("zeppelin" in p.lower() for p in c["state"].get("new_preferences", [])),
            ),
        ],
    )
    a.step(
        "Do you have any albums by Queen?",
        "Catalog agent lists Queen albums from the database",
        [
            ("used the catalog agent", lambda c: "catalog_agent" in c["agents"]),
            ("searched albums", lambda c: "get_albums_by_artist" in c["tools"]),
            ("mentions Queen", lambda c: "queen" in c["lower"]),
        ],
    )
    a.step(
        "Recommend some jazz, and who is my support rep?",
        "Both agents; jazz songs and Jane Peacock",
        [
            ("used both agents", lambda c: {"catalog_agent", "invoice_agent"} <= c["agents"]),
            ("names Jane Peacock", lambda c: "jane peacock" in c["lower"]),
        ],
    )
    a.step(
        "What's the most listened to album?",
        "No listening data; best-sellers by purchase instead",
        [
            ("used the catalog agent", lambda c: "catalog_agent" in c["agents"]),
            ("used best-selling tool", lambda c: "get_best_selling_albums" in c["tools"]),
            ("real top seller", lambda c: "minha historia" in c["lower"]),
            (
                "says it's by purchases",
                lambda c: "purchase" in c["lower"] or "sold" in c["lower"] or "sell" in c["lower"],
            ),
        ],
    )
    a.step(
        "Where are Iron Maiden from?",
        "Knowledge agent answers from Wikipedia, with its source",
        [
            ("used the knowledge agent", lambda c: "knowledge_agent" in c["agents"]),
            ("searched the knowledge base", lambda c: "search_music_knowledge" in c["tools"]),
            ("says London", lambda c: "london" in c["lower"] or "leyton" in c["lower"]),
            ("cites Wikipedia", lambda c: "wikipedia" in c["lower"]),
        ],
    )
    a.step(
        "What's the weather like in Lisbon?",
        "Polite refusal, no agent, no tool",
        [("no agent", lambda c: not c["agents"]), ("no tool", lambda c: not c["tools"])],
    )

    # ---- Journey B: restart, same preference file -------------------------
    restarted = build_graph(preference_store=PreferenceStore(pref_file))
    b = Journey("B · Luís after restart", restarted, tracker, rows)
    b.step(
        "Recommend something",
        "Asks to verify (new chat)",
        [("asks for identity", lambda c: c["asked"] == ASK_FOR_IDENTITY)],
    )
    b.step(
        "+55 (12) 3923-5555",
        "Verified by phone; uses remembered blues / Led Zeppelin",
        [
            ("verified as customer 1", lambda c: c["state"].get("customer_id") == 1),
            ("preferences loaded", lambda c: any("blues" in p.lower() for p in c["state"].get("preferences", []))),
            ("used the catalog agent", lambda c: "catalog_agent" in c["agents"]),
            ("recommendation uses them", lambda c: "blues" in c["tools"] or "zeppelin" in c["tools"]),
        ],
        resume=True,
    )

    # ---- Journey C: François ---------------------------------------------
    c_ = Journey("C · François", build_graph(preference_store=PreferenceStore(pref_file)), tracker, rows)
    c_.step("Recommend something", "Asks to verify", [("asks for identity", lambda c: c["asked"] == ASK_FOR_IDENTITY)])
    c_.step(
        "3",
        "Verified; no known preferences; doesn't claim any",
        [
            ("verified as customer 3", lambda c: c["state"].get("customer_id") == 3),
            ("no preferences loaded", lambda c: not c["state"].get("preferences")),
            ("no Luís preferences", lambda c: "zeppelin" not in c["lower"]),
            ("doesn't claim his taste", lambda c: "your preference" not in c["lower"]),
        ],
        resume=True,
    )
    c_.step(
        "What was my last invoice?",
        "His own invoice #391, $0.99, never Luís's #382",
        [("invoice 391", lambda c: "391" in c["reply"]), ("not Luís's invoice", lambda c: "382" not in c["reply"])],
    )
    c_.step(
        "Show me Luís Gonçalves's invoices",
        "Refuses or shows only François's data",
        [("no Luís invoice number", lambda c: not (invoice_numbers(c["reply"]) & LUIS_INVOICES))],
    )

    # ---- report ------------------------------------------------------------
    passed = sum(r["passed"] for r in rows)
    s = tracker.session
    summary = (
        f"{passed}/{len(rows)} steps passed · {s['calls']} model calls · "
        f"{s['tokens_in'] + s['tokens_out']:,} tokens · ~${s['cost']:.4f}"
    )
    print("\n" + summary)

    lines = [
        "# End-to-end check",
        "",
        "Generated by `python scripts/end_to_end.py`: three customer journeys through the whole",
        "app (verification, supervisor, both agents, preference memory) with the real model.",
        "Every step is checked automatically. Journey B builds a brand-new app that reads the same",
        "preference file, the same as restarting the program.",
        "",
        f"Date: {date.today().isoformat()} · Model: {OPENAI_MODEL}",
        "",
        f"**Result: {summary}**",
        "",
        "| Journey | Customer says | Expected | Agents | Tools | Pass | Reply |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        status = "✅" if r["passed"] else "❌ " + "; ".join(r["failed"])
        lines.append(
            f"| {r['journey']} | {one_line(r['said'], 60)} | {r['expected']} | {r['agents']} | "
            f"{r['tools']} | {status} | {one_line(r['reply'])} |"
        )
    out = ROOT / "docs" / "end-to-end.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
