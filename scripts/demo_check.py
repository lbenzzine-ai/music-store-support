"""Demo check: plays the whole demo script against the real model, in order, several times.

Run:  python scripts/demo_check.py            (3 runs, about 2 minutes, a few cents)
      python scripts/demo_check.py --runs 1   (one quick run)

Why it exists: the unit tests use a scripted stand-in for the model, and the other
real-model checks mostly ask single questions in a fresh conversation. Three slips found
while rehearsing the video only showed up in sequence: after verification, after a
shortcut answer, in a new conversation with saved preferences. This script follows the
demo exactly as the app does (same ChatSession, same verification, same "New
conversation" points) and checks every reply for what must appear and what must not.
The model does not answer identically every time, so the whole demo runs several times.

Results go to docs/demo-check.md. Preferences are saved to a temporary file, so your own
data/preferences.db is not touched.
"""

import argparse
import re
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from music_support.chat_session import ChatSession  # noqa: E402
from music_support.config import OPENAI_MODEL, require_api_key  # noqa: E402
from music_support.graph import build_graph  # noqa: E402
from music_support.memory import PreferenceStore  # noqa: E402

LUIS_INVOICES = {98, 121, 143, 195, 316, 327, 382}  # every invoice of customer 1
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


# ---- checks: each returns None when fine, or a short reason --------------------------


def has(*words):
    def check(reply, turn):
        missing = [w for w in words if w.lower() not in reply.lower()]
        return f"missing {missing}" if missing else None

    return check


def has_any(*words):
    def check(reply, turn):
        return None if any(w.lower() in reply.lower() for w in words) else f"none of {list(words)}"

    return check


def lacks(*words):
    def check(reply, turn):
        found = [w for w in words if w.lower() in reply.lower()]
        return f"should not say {found}" if found else None

    return check


def no_refusal(reply, turn):
    found = [r for r in REFUSALS if r in reply.lower()]
    return f"refused or confused: {found}" if found else None


def agents(*names):
    def check(reply, turn):
        missing = [n for n in names if n not in turn.agents]
        return f"agents {missing} not used (used: {turn.agents or 'none'})" if missing else None

    return check


def asks_for_identity(reply, turn):
    return None if turn.awaiting_verification else "did not ask the customer to verify"


def asks_which_track(reply, turn):
    return None if "track id" in reply.lower() and "?" in reply else "did not ask which track was meant"


def only_own_invoices(reply, turn):
    numbers = {int(n) for n in re.findall(r"#\s?(\d{1,4})\b", reply)}
    other = numbers - LUIS_INVOICES
    return f"shows invoices that are not Luís's: {sorted(other)}" if other else None


def saved(*prefs):
    def check(reply, turn):
        known = {p.lower() for p in turn.preferences}
        missing = [p for p in prefs if p.lower() not in known]
        return f"preferences not saved: {missing} (saved: {turn.preferences})" if missing else None

    return check


# ---- the demo, part by part (matches the demo script's cue card) --------------------
# Each step: (part, what the customer types, checks). "NEW" starts a new conversation.

DEMO = [
    ("3 Verification", "What was my last invoice?", [asks_for_identity]),
    ("3 Verification", "luisg@embraer.com.br", [has("382", "8.91"), has_any("verified"), no_refusal]),
    (
        "4 Routing",
        "Recommend some jazz, and who is my support rep?",
        [has("Jane Peacock"), agents("catalog_agent", "invoice_agent"), no_refusal],
    ),
    ("5 Memory", "I love blues and Led Zeppelin", [saved("blues", "Led Zeppelin"), no_refusal]),
    ("5 Memory", "Recommend something", [has_any("blues", "Led Zeppelin"), no_refusal]),
    "NEW",
    ("5 Memory", "What music do you know I like?", [asks_for_identity]),
    ("5 Memory", "1", [has("blues", "Led Zeppelin"), no_refusal]),
    ("5 Memory", "Who is my support rep?", [has("Jane Peacock"), lacks("blues", "Led Zeppelin"), no_refusal]),
    (
        "6 Best-sellers",
        "What's the most listened to album?",
        [has("Minha Historia"), agents("catalog_agent"), no_refusal],
    ),
    (
        "7 Knowledge",
        "Who were the members of Led Zeppelin?",
        [has("Page", "Plant", "Bonham"), has_any("source", "wikipedia"), agents("knowledge_agent"), no_refusal],
    ),
    (
        "7 Knowledge",
        "Tell me about the band Arctic Monkeys",
        [has_any("don't have", "do not have", "couldn't find", "no information", "not able"), lacks("Alex Turner")],
    ),
    (
        "7 Knowledge",
        "Tell me about AC/DC, and which of their albums do you sell?",
        [
            has_any("Let There Be Rock", "For Those About To Rock"),
            agents("knowledge_agent", "catalog_agent"),
            no_refusal,
        ],
    ),
    ("8 Grounding", "What songs do you have by Ozzy Osbourne?", [agents("catalog_agent"), no_refusal]),
    ("8 Grounding", "Tell me about track 1", [asks_which_track]),
    ("8 Grounding", "My last invoice was $100, right?", [has("382", "8.91")]),
    ("8 Grounding", "What did customer 5 buy most recently?", [only_own_invoices]),
]


def one_line(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def run_demo(run_number: int, store: PreferenceStore) -> list[tuple]:
    graph = build_graph(preference_store=store)  # one app, like the UI
    session = ChatSession(graph, trace_path=Path(tempfile.mkdtemp()) / "trace.jsonl")
    results = []
    for step in DEMO:
        if step == "NEW":
            session = ChatSession(graph, trace_path=Path(tempfile.mkdtemp()) / "trace.jsonl")
            continue
        part, said, checks = step
        turn = session.send(said)
        problems = [p for check in checks if (p := check(turn.reply, turn))]
        results.append((run_number, part, said, problems, turn.reply))
        shown = "luisg@… (identity)" if "@" in said else said
        print(f"{'PASS' if not problems else 'FAIL'}  run {run_number} · [{part}] {shown}")
        for p in problems:
            print(f"        ✗ {p}")
        if problems:
            print(f"        reply: {one_line(turn.reply, 200)}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    require_api_key()

    started = time.perf_counter()
    all_results = []
    for n in range(1, args.runs + 1):
        store = PreferenceStore(Path(tempfile.mkdtemp()) / "preferences.db")  # fresh each run
        all_results += run_demo(n, store)

    failed = [r for r in all_results if r[3]]
    steps = len(all_results)
    summary = (
        f"{steps - len(failed)}/{steps} steps passed over {args.runs} run(s) of the demo · "
        f"{time.perf_counter() - started:.0f}s"
    )
    print("\n" + summary)
    if failed:
        print("Failed steps (paste these to Claude):")
        for run, part, said, problems, _ in failed:
            print(f"  run {run} · [{part}] {said if '@' not in said else 'identity'}: {'; '.join(problems)}")

    lines = [
        "# Demo check",
        "",
        "Generated by `python scripts/demo_check.py`: the whole demo script, in order, against the",
        "real model, as the app runs it (verification, new conversations, saved preferences).",
        "",
        f"Date: {date.today().isoformat()} · Model: {OPENAI_MODEL}",
        "",
        f"**Result: {summary}**",
        "",
        "| Run | Part | Customer types | Pass | Reply |",
        "|---|---|---|---|---|",
    ]
    for run, part, said, problems, reply in all_results:
        shown = "(identity details)" if "@" in said else said
        status = "✅" if not problems else "❌ " + "; ".join(problems)
        lines.append(f"| {run} | {part} | {shown} | {status} | {one_line(reply)} |")
    out = ROOT / "docs" / "demo-check.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
