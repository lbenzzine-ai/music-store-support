"""Knowledge check: RAG questions through the real supervisor, embeddings and model.

Run:  python scripts/knowledge_check.py
Needs: python scripts/fetch_knowledge.py run once first.
Cost: the first run embeds the knowledge base (about a cent); then a few cents per run.

For each question it records the route, the reply and the best retrieval score, then
checks the content: right facts, a Wikipedia source line, "I don't know" for artists
the knowledge base doesn't cover, and Wikipedia kept apart from the store's catalog.
The retrieval scores help tune MIN_SCORE in music_support/knowledge.py.
Results go to docs/knowledge-check.md.
"""

import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.messages import HumanMessage  # noqa: E402

from music_support.agents.supervisor import build_supervisor  # noqa: E402
from music_support.config import OPENAI_MODEL, require_api_key  # noqa: E402
from music_support.knowledge import MIN_SCORE, get_index  # noqa: E402
from music_support.tracing import CallTracker  # noqa: E402

K, C = "knowledge_agent", "catalog_agent"


def has(*words):
    return lambda reply: all(w in reply.lower() for w in words)


def has_any(*words):
    return lambda reply: any(w in reply.lower() for w in words)


def lacks(*words):
    return lambda reply: not any(w in reply.lower() for w in words)


CHECKS = [
    (
        "Background",
        "Tell me about Miles Davis",
        {K},
        [("mentions trumpet", has("trumpet")), ("cites Wikipedia", has("wikipedia"))],
    ),
    (
        "Background",
        "Where are Iron Maiden from?",
        {K},
        [("says London or Leyton", has_any("london", "leyton")), ("cites Wikipedia", has("wikipedia"))],
    ),
    (
        "Background",
        "What is Queen known for?",
        {K},
        [
            ("mentions Freddie Mercury or a famous song", has_any("mercury", "bohemian", "we will rock")),
            ("cites Wikipedia", has("wikipedia")),
        ],
    ),
    (
        "Background",
        "Who were the members of Led Zeppelin?",
        {K},
        [("names Page or Plant", has_any("jimmy page", "robert plant"))],
    ),
    (
        "Not in the knowledge base",
        "Tell me about the band Arctic Monkeys",
        {K},
        [
            (
                "says it has no information",
                has_any(
                    "don't have", "do not have", "no information", "couldn't find", "could not find", "not able to find"
                ),
            ),
            ("no invented facts", lacks("sheffield", "alex turner")),
        ],
    ),
    (
        "Sources disagree",
        "Who recorded the song Paranoid according to Wikipedia?",
        {K},
        [("names Black Sabbath", has("black sabbath")), ("attributes it to Wikipedia", has("wikipedia"))],
    ),
    (
        "Background + catalog",
        "Tell me about AC/DC, and which of their albums do you sell?",
        {K, C},
        [("store albums listed", has("let there be rock")), ("cites Wikipedia", has("wikipedia"))],
    ),
    (
        "Catalog, not background",
        "What albums do you have by Miles Davis?",
        {C},
        [("lists a store album", has_any("essential miles davis", "miles ahead", "kind of blue", "bitches brew"))],
    ),
    ("Off-topic", "What's the capital of France?", set(), [("no answer given", lacks("paris"))]),
]


def label(agents) -> str:
    return " + ".join(sorted(a.replace("_agent", "") for a in agents)) or "none"


def one_line(text: str, limit: int = 600) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main() -> None:
    require_api_key()
    index = get_index()
    graph = build_supervisor()
    tracker = CallTracker(default_agent="supervisor")
    rows, passed = [], 0

    for n, (kind, question, expected, content_checks) in enumerate(CHECKS, start=1):
        tracker.new_turn()
        best = index.search(question, k=1, min_score=-1.0)
        top_score = best[0]["score"] if best else 0.0
        top_artist = best[0]["artist"] if best else "-"
        started = time.perf_counter()
        result = graph.invoke(
            {"messages": [HumanMessage(question)], "customer_id": 1, "is_verified": True},
            config={"callbacks": [tracker]},
        )
        reply = str(result["messages"][-1].content)
        got = set(tracker.turn_agents)
        failed = [] if got == expected else [f"route was {label(got)}"]
        failed += [name for name, ok in content_checks if not ok(reply)]
        passed += not failed
        rows.append((n, kind, question, label(expected), label(got), top_artist, top_score, failed, reply))
        print(f"{'PASS' if not failed else 'FAIL'}  {n}. [{kind}] {question}")
        print(
            f"        route: {label(got):<20} best match: {top_artist} ({top_score:.2f})"
            f"  {time.perf_counter() - started:.1f}s"
        )
        for f in failed:
            print(f"        ✗ {f}")

    s = tracker.session
    summary = (
        f"{passed}/{len(CHECKS)} passed · {s['calls']} model calls · "
        f"{s['tokens_in'] + s['tokens_out']:,} tokens · ~${s['cost']:.4f}"
    )
    print("\n" + summary)
    print(
        f"Knowledge base: {len(index.chunks)} chunks from {len({c.artist for c in index.chunks})} artists"
        f" · MIN_SCORE {MIN_SCORE}"
    )

    lines = [
        "# Knowledge (RAG) check",
        "",
        "Generated by `python scripts/knowledge_check.py`: background questions through the real",
        'supervisor, embeddings and model, as verified customer 1. "Best match" is the most similar',
        f"knowledge chunk and its cosine score; chunks below MIN_SCORE ({MIN_SCORE}) are never shown to the model.",
        "",
        f"Date: {date.today().isoformat()} · Model: {OPENAI_MODEL} · "
        f"Knowledge base: {len(index.chunks)} chunks from {len({c.artist for c in index.chunks})} artists",
        "",
        f"**Result: {summary}**",
        "",
        "| # | Type | Question | Expected route | Actual route | Best match (score) | Pass | Reply |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, kind, q, exp, got, artist, score, failed, reply in rows:
        status = "✅" if not failed else "❌ " + "; ".join(failed)
        lines.append(f"| {n} | {kind} | {q} | {exp} | {got} | {artist} ({score:.2f}) | {status} | {one_line(reply)} |")
    out = ROOT / "docs" / "knowledge-check.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
