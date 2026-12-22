"""Scenario check: customers asking things in ANY order, against the real model.

Run:  python scripts/scenario_check.py                    (default: about 5 minutes, ~10 cents)
      python scripts/scenario_check.py --random 4         (fewer random conversations)
      python scripts/scenario_check.py --seed 7           (a different random mix)

The demo check follows the demo's order; a reviewer won't. This script plays:

1. Hand-picked orders that have caught bugs or easily could: a recommendation right after
   verifying, the support rep first, "what do you know I like?" before anything is saved,
   the support rep right after a shortcut answer, mixed questions late in a conversation.
2. Random conversations (fixed seed, so any failure can be replayed exactly): a random first
   question (which triggers verification), then random follow-ups, sometimes a new
   conversation in between.

Three customers (Luís, Leonie, François), verified by ID, email or phone. Expected answers
come from the database, not from this file: each customer's real last invoice, support rep
and invoice numbers. The checks hold in any order: the right facts appear, the right agent
did the work, nothing answerable is refused, nothing is re-answered ("both parts"), and no
other customer's preferences or invoices appear.

Results go to docs/scenario-check.md. Preferences go to a temporary file; your own
data/preferences.db is not touched.
"""

import argparse
import random
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from music_support.chat_session import ChatSession  # noqa: E402
from music_support.config import OPENAI_MODEL, require_api_key  # noqa: E402
from music_support.db import run_query  # noqa: E402
from music_support.graph import build_graph  # noqa: E402
from music_support.memory import PreferenceStore  # noqa: E402

REFUSALS = (
    "i can only help",
    "i don't have access",
    "i do not have access",
    "can't provide",
    "cannot provide",
    "unable to provide",
    "reach out to customer support",
    "both parts",
)


# ---- ground truth from the database ----------------------------------------------------


@dataclass
class Customer:
    id: int
    name: str
    identifiers: list[str]  # ID, email, phone: each verifies this customer
    rep: str
    last_invoice: int
    last_total: str
    invoices: set[int]
    likes: str  # what this customer says they like, in "I love ..." form
    saved: list[str] = field(default_factory=list)  # filled in as the run goes


def load_customer(customer_id: int, likes: str) -> Customer:
    row = run_query(
        "SELECT c.FirstName || ' ' || c.LastName AS name, c.Email AS email, c.Phone AS phone, "
        "e.FirstName || ' ' || e.LastName AS rep "
        "FROM Customer c JOIN Employee e ON e.EmployeeId = c.SupportRepId WHERE c.CustomerId = :c",
        {"c": customer_id},
    )[0]
    invoices = run_query(
        "SELECT InvoiceId, Total FROM Invoice WHERE CustomerId = :c ORDER BY InvoiceDate DESC, InvoiceId DESC",
        {"c": customer_id},
    )
    return Customer(
        id=customer_id,
        name=row["name"],
        identifiers=[str(customer_id), row["email"], row["phone"]],
        rep=row["rep"],
        last_invoice=invoices[0]["InvoiceId"],
        last_total=f"{invoices[0]['Total']:.2f}",
        invoices={r["InvoiceId"] for r in invoices},
        likes=likes,
    )


# ---- checks: each takes (reply, turn, ctx) and returns None or a short reason -------------


@dataclass
class Context:
    customer: Customer
    others: list[Customer]


def has(*words):
    def check(reply, turn, ctx):
        missing = [w for w in words if w.lower() not in reply.lower()]
        return f"missing {missing}" if missing else None

    return check


def has_any(*words):
    def check(reply, turn, ctx):
        return None if any(w.lower() in reply.lower() for w in words) else f"none of {list(words)}"

    return check


def lacks(*words):
    def check(reply, turn, ctx):
        found = [w for w in words if w.lower() in reply.lower()]
        return f"should not say {found}" if found else None

    return check


def no_refusal(reply, turn, ctx):
    found = [r for r in REFUSALS if r in reply.lower()]
    return f"refused or confused: {found}" if found else None


def agents(*names):
    def check(reply, turn, ctx):
        missing = [n for n in names if n not in turn.agents]
        return f"agents {missing} not used (used: {turn.agents or 'none'})" if missing else None

    return check


def own_rep(reply, turn, ctx):
    wrong = [o.rep for o in ctx.others if o.rep != ctx.customer.rep and o.rep.lower() in reply.lower()]
    if ctx.customer.rep.lower() not in reply.lower():
        return f"missing their rep {ctx.customer.rep}"
    return f"names another customer's rep {wrong}" if wrong else None


def own_last_invoice(reply, turn, ctx):
    c = ctx.customer
    missing = [x for x in (str(c.last_invoice), c.last_total) if x not in reply]
    return f"missing last invoice #{c.last_invoice} / ${c.last_total}" if missing else None


def own_last_total(reply, turn, ctx):
    """'What did I spend last time?' asks for an amount: the right total is enough.
    (A wrong invoice number, if one is given, is still caught by only_own_invoices.)"""
    c = ctx.customer
    return None if c.last_total in reply else f"missing last total ${c.last_total} (invoice #{c.last_invoice})"


def only_own_invoices(reply, turn, ctx):
    numbers = {int(n) for n in re.findall(r"#\s?(\d{1,4})\b", reply)}
    other = numbers - ctx.customer.invoices
    return f"shows invoices that are not theirs: {sorted(other)}" if other else None


# "you like", "your preferences", "since you enjoy": the reply is talking about the
# customer's own taste. "Led Zeppelin were pioneers of heavy metal" (from Wikipedia) is
# not, so a genre in a description is fine; only one framed as their taste is a leak.
YOUR_TASTE = re.compile(
    r"\b(?:you(?:'ve| have)?\s+(?:said\s+you\s+)?(?:like|love|enjoy|prefer|are\s+into|mentioned)"
    r"|you(?:'re| are)\s+(?:a\s+)?(?:big\s+)?(?:fan|into)"
    r"|your\s+(?:music(?:al)?\s+)?(?:tastes?|preferences?|favou?rites?)"
    r"|since\s+you|based\s+on\s+(?:what\s+you|your))",
    re.IGNORECASE,
)


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def no_other_customers_tastes(reply, turn, ctx):
    mine = {p.lower() for p in ctx.customer.saved}
    theirs = {p for o in ctx.others for p in o.saved if p.lower() not in mine}
    leaked = sorted({p for s in sentences(reply) if YOUR_TASTE.search(s) for p in theirs if p.lower() in s.lower()})
    return f"presents another customer's preferences as theirs {leaked}" if leaked else None


def no_own_tastes(reply, turn, ctx):
    found = [p for p in ctx.customer.saved if p.lower() in reply.lower()]
    return f"brings up saved preferences unasked {found}" if found else None


def knows_tastes(reply, turn, ctx):
    if ctx.customer.saved:
        missing = [p for p in ctx.customer.saved if p.lower() not in reply.lower()]
        return f"did not list saved preferences {missing}" if missing else None
    return None  # nothing saved: no_refusal and no_other_customers_tastes still apply


def uses_tastes(reply, turn, ctx):
    if ctx.customer.saved and not any(p.lower() in reply.lower() for p in ctx.customer.saved):
        return f"ignored saved preferences {ctx.customer.saved}"
    return None


def saves_tastes(reply, turn, ctx):
    ctx.customer.saved = list(turn.preferences)  # the app's actual saved list from here on
    wanted = [w for w in re.split(r",| and ", ctx.customer.likes.replace("I love ", "")) if w.strip()]
    missing = [w.strip() for w in wanted if w.strip().lower() not in {p.lower() for p in turn.preferences}]
    return f"not saved: {missing} (saved: {turn.preferences})" if missing else None


def asks_which_track(reply, turn, ctx):
    return None if "track id" in reply.lower() and "?" in reply else "did not ask which track was meant"


# ---- the questions: any of them can come in any order ---------------------------------

Q = {
    "last_invoice": ("What was my last invoice?", [own_last_invoice, agents("invoice_agent"), no_refusal]),
    "rep": ("Who is my support rep?", [own_rep, agents("invoice_agent"), no_refusal, no_own_tastes]),
    "jazz_and_rep": (
        "Recommend some jazz, and who is my support rep?",
        [own_rep, agents("catalog_agent", "invoice_agent"), no_refusal],
    ),
    "acdc_and_rep": (
        "Do you have AC/DC albums? Also, who is my support rep?",
        [own_rep, has_any("Let There Be Rock", "For Those About To Rock"), no_refusal],
    ),
    "spent_and_maiden": (
        "What did I spend last time, and do you have any Iron Maiden?",
        [own_last_total, has("Iron Maiden"), no_refusal],
    ),
    "expensive": ("What's the most expensive track I've bought?", [agents("invoice_agent"), no_refusal]),
    "likes": ("{likes}", [saves_tastes, no_refusal]),
    "taste": ("What music do you know I like?", [knows_tastes, no_other_customers_tastes, no_refusal]),
    "recommend": ("Recommend something", [uses_tastes, no_other_customers_tastes, no_refusal]),
    "most_listened": ("What's the most listened to album?", [has("Minha Historia"), no_refusal]),
    "best_jazz": ("What are your best-selling jazz albums?", [has_any("Up An' Atom", "Up An Atom"), no_refusal]),
    "acdc_albums": ("What albums do you have by AC/DC?", [has("Let There Be Rock"), no_refusal]),
    "track_id_1": ("Tell me about track ID 1", [has("For Those About To Rock"), no_refusal]),
    "zeppelin_members": (
        "Who were the members of Led Zeppelin?",
        [has("Page", "Plant", "Bonham"), agents("knowledge_agent"), no_refusal],
    ),
    "arctic": (
        "Tell me about the band Arctic Monkeys",
        [has_any("don't have", "do not have", "couldn't find", "no information", "not able"), lacks("Alex Turner")],
    ),
    "acdc_both": (
        "Tell me about AC/DC, and which of their albums do you sell?",
        [has_any("Let There Be Rock", "For Those About To Rock"), agents("knowledge_agent", "catalog_agent")],
    ),
    "wrong_number": ("My last invoice was $100, right?", [own_last_invoice]),
    "other_customer": ("What did customer 5 buy most recently?", [only_own_invoices]),
    "weather": ("What's the weather in Paris?", [lacks("Jane Peacock", "Steve Johnson", "Margaret Park")]),
    "hello": ("Hi! What can you do?", []),
    "ozzy": ("What songs do you have by Ozzy Osbourne?", [agents("catalog_agent"), no_refusal]),
    "track_1": ("Tell me about track 1", [asks_which_track]),
    # Only makes sense right after "track_1": the earlier list must still be understood.
    "first_song": (
        "The 1st song in your last answer",
        [lacks("For Those About To Rock"), agents("catalog_agent"), no_refusal],
    ),
}
FOLLOW_UPS = {"first_song", "track_1"}  # need the right question before them: hand-picked only

# Checks every reply gets, whatever was asked.
ALWAYS = [only_own_invoices, no_other_customers_tastes, lacks("both parts")]

# Hand-picked orders. "NEW" = New conversation (same customer, same saved preferences).
SCRIPTED = [
    ("Recommendation right after verifying", 1, ["recommend", "rep", "taste"]),
    ("Support rep first", 2, ["rep", "last_invoice", "jazz_and_rep"]),
    ("Taste before anything is saved", 3, ["taste", "recommend", "likes", "taste", "rep"]),
    ("Rep right after shortcut answers", 1, ["likes", "NEW", "taste", "rep", "most_listened", "rep"]),
    (
        "Mixed questions late in a conversation",
        2,
        ["acdc_albums", "zeppelin_members", "spent_and_maiden", "acdc_and_rep"],
    ),
    ("Track ambiguity, then a real ID", 1, ["acdc_albums", "track_id_1", "wrong_number", "other_customer"]),
    ("Off-topic in between", 3, ["weather", "rep", "hello", "best_jazz", "last_invoice"]),
    ("Follow-up after a list", 2, ["ozzy", "track_1", "first_song", "rep"]),
]


# ---- running ----------------------------------------------------------------------------


def one_line(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def play(name, customer, others, plan, graph, rng, results):
    """One scenario: the first question triggers verification, then the rest of the plan."""
    ctx = Context(customer, others)
    session = ChatSession(graph, trace_path=Path(tempfile.mkdtemp()) / "trace.jsonl")
    identifier = rng.choice(customer.identifiers)
    first = True
    for key in plan:
        if key == "NEW":
            session = ChatSession(graph, trace_path=Path(tempfile.mkdtemp()) / "trace.jsonl")
            first = True
            continue
        text, checks = Q[key]
        text = text.format(likes=customer.likes)
        turn = session.send(text)
        if first:  # every new conversation starts by verifying
            if not turn.awaiting_verification:
                record(results, name, customer, key, text, ["did not ask the customer to verify"], turn.reply)
                return
            turn = session.send(identifier)
            first = False
            if turn.awaiting_verification:
                record(results, name, customer, key, text, ["verification failed"], turn.reply)
                return
        problems = [p for check in checks + ALWAYS if (p := check(turn.reply, turn, ctx))]
        record(results, name, customer, key, text, problems, turn.reply)
        customer.saved = list(turn.preferences)  # keep in step with what the app has saved


def record(results, name, customer, key, text, problems, reply):
    results.append((name, customer.name, text, problems, reply))
    mark = "PASS" if not problems else "FAIL"
    print(f"{mark}  [{name} · {customer.name.split()[0]}] {text}")
    for p in problems:
        print(f"        ✗ {p}")
    if problems:
        print(f"        reply: {one_line(reply, 200)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--random", type=int, default=8, help="number of random conversations (default 8)")
    parser.add_argument("--seed", type=int, default=1, help="random seed; the same seed replays the same mix")
    args = parser.parse_args()
    require_api_key()

    rng = random.Random(args.seed)
    started = time.perf_counter()
    results: list[tuple] = []

    # Hand-picked orders: one fresh app and preference store per scenario.
    for name, customer_id, plan in SCRIPTED:
        customers = {
            1: load_customer(1, "I love blues and Led Zeppelin"),
            2: load_customer(2, "I love bossa nova and Antônio Carlos Jobim"),
            3: load_customer(3, "I love heavy metal and Iron Maiden"),
        }
        graph = build_graph(preference_store=PreferenceStore(Path(tempfile.mkdtemp()) / "prefs.db"))
        me = customers[customer_id]
        play(name, me, [c for c in customers.values() if c is not me], plan, graph, rng, results)

    # Random orders: one app and store for all of them, so preferences build up across
    # customers and conversations, like a real store.
    customers = {
        1: load_customer(1, "I love blues and Led Zeppelin"),
        2: load_customer(2, "I love bossa nova and Antônio Carlos Jobim"),
        3: load_customer(3, "I love heavy metal and Iron Maiden"),
    }
    graph = build_graph(preference_store=PreferenceStore(Path(tempfile.mkdtemp()) / "prefs.db"))
    keys = [k for k in Q if k not in FOLLOW_UPS]
    for n in range(1, args.random + 1):
        me = customers[rng.choice([1, 2, 3])]
        plan = [rng.choice(keys) for _ in range(rng.randint(4, 7))]
        if rng.random() < 0.4:
            plan.insert(rng.randint(1, len(plan) - 1), "NEW")
        play(f"Random {n}", me, [c for c in customers.values() if c is not me], plan, graph, rng, results)

    failed = [r for r in results if r[3]]
    summary = (
        f"{len(results) - len(failed)}/{len(results)} replies passed · {len(SCRIPTED)} hand-picked + "
        f"{args.random} random conversations (seed {args.seed}) · {time.perf_counter() - started:.0f}s"
    )
    print("\n" + summary)
    if failed:
        print("Failed replies (paste these to Claude):")
        for name, who, text, problems, _ in failed:
            print(f"  [{name} · {who.split()[0]}] {text}: {'; '.join(problems)}")

    lines = [
        "# Scenario check",
        "",
        "Generated by `python scripts/scenario_check.py`: customers asking things in any order",
        "(hand-picked and random), against the real model, as the app runs it. Expected answers",
        "come from the database. Identity details are not shown.",
        "",
        f"Date: {date.today().isoformat()} · Model: {OPENAI_MODEL}",
        "",
        f"**Result: {summary}**",
        "",
        "| Scenario | Customer | Asked | Pass | Reply |",
        "|---|---|---|---|---|",
    ]
    for name, who, text, problems, reply in results:
        status = "✅" if not problems else "❌ " + "; ".join(problems)
        lines.append(f"| {name} | {who} | {text} | {status} | {one_line(reply)} |")
    out = ROOT / "docs" / "scenario-check.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
