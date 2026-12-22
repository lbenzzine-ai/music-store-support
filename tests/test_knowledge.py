"""RAG tests: chunking, the index, the search tool, the knowledge agent and routing.

All offline: a tiny word-hashing embedder stands in for OpenAI embeddings, and
three short sample pages stand in for the Wikipedia files.
"""

import hashlib
import json
import re

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from music_support.agents.knowledge_agent import build_knowledge_agent
from music_support.agents.supervisor import build_supervisor
from music_support.knowledge import KnowledgeIndex, chunk_document, load_chunks, parse_document, set_index
from music_support.tools.knowledge import search_music_knowledge
from music_support.tracing import CallTracker
from tests.test_agents import ScriptedModel, tool_call

PAGES = {
    "miles-davis.md": (
        "Miles Davis",
        "Miles Davis",
        "Miles Davis was an American jazz trumpeter, bandleader and composer.\n\n"
        "== Kind of Blue ==\n\nKind of Blue, recorded in 1959, is his best known album and a landmark of modal jazz.",
    ),
    "iron-maiden.md": (
        "Iron Maiden",
        "Iron Maiden",
        "Iron Maiden are an English heavy metal band formed in Leyton, East London, in 1975 by bassist Steve Harris.",
    ),
    "black-sabbath.md": (
        "Black Sabbath",
        "Black Sabbath",
        "Black Sabbath were an English heavy metal band from Birmingham. Their 1970 album Paranoid "
        "includes the song Paranoid, sung by Ozzy Osbourne.",
    ),
}


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Offline stand-in for embeddings: hash each word into one of 256 buckets."""
    vectors = []
    for text in texts:
        v = np.zeros(256)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        vectors.append(v.tolist())
    return vectors


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "wikipedia"
    folder.mkdir()
    for name, (artist, title, body) in PAGES.items():
        url = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
        (folder / name).write_text(
            f"---\nartist: {artist}\ntitle: {title}\nurl: {url}\nlicense: CC BY-SA 4.0\n---\n\n{body}\n"
        )
    (folder / "ATTRIBUTION.md").write_text("# Attribution\n")
    return folder


@pytest.fixture
def index(docs, tmp_path):
    built = KnowledgeIndex.load_or_build(docs, tmp_path, embed=fake_embed, min_score=0.15)
    set_index(built)
    yield built
    set_index(None)


# ---- chunking ----------------------------------------------------------------


def test_parse_document_reads_header():
    meta, body = parse_document("---\nartist: Queen\nurl: https://x\n---\n\nText here.")
    assert meta == {"artist": "Queen", "url": "https://x"}
    assert body == "Text here."


def test_chunks_keep_section_and_source():
    meta = {"artist": "Miles Davis", "title": "Miles Davis", "url": "https://w/Miles"}
    chunks = chunk_document(meta, PAGES["miles-davis.md"][2])
    assert [c.section for c in chunks] == ["Introduction", "Kind of Blue"]
    assert all(c.url == "https://w/Miles" for c in chunks)
    assert chunks[1].for_embedding().startswith("Miles Davis — Kind of Blue")


def test_long_text_is_split_with_overlap():
    body = " ".join(f"Sentence number {i} about the band." for i in range(200))
    chunks = chunk_document({"artist": "X"}, body, size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c.text) <= 460 for c in chunks)
    assert chunks[0].text[-20:] in chunks[1].text  # overlap carries context forward


def test_attribution_file_is_not_indexed(docs):
    assert {c.artist for c in load_chunks(docs)} == {"Miles Davis", "Iron Maiden", "Black Sabbath"}


# ---- index -------------------------------------------------------------------


def test_search_finds_the_right_artist(index):
    hits = index.search("Where were Iron Maiden formed? London?")
    assert hits[0]["artist"] == "Iron Maiden"
    assert hits[0]["url"].endswith("/Iron_Maiden")


def test_unrelated_question_finds_nothing(index):
    assert index.search("quantum chromodynamics lattice gauge theory") == []


def test_index_is_cached_until_pages_change(docs, tmp_path):
    calls = []

    def counting_embed(texts):
        calls.append(len(texts))
        return fake_embed(texts)

    KnowledgeIndex.load_or_build(docs, tmp_path, embed=counting_embed)
    first = len(calls)
    KnowledgeIndex.load_or_build(docs, tmp_path, embed=counting_embed)
    assert len(calls) == first  # cache hit: nothing re-embedded
    (docs / "iron-maiden.md").write_text(
        (docs / "iron-maiden.md").read_text() + "\nThey released The Number of the Beast in 1982.\n"
    )
    KnowledgeIndex.load_or_build(docs, tmp_path, embed=counting_embed)
    assert len(calls) > first  # pages changed: rebuilt
    assert json.loads((tmp_path / "index.json").read_text())["chunks"] >= 3


def test_missing_pages_give_a_clear_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="fetch_knowledge.py"):
        KnowledgeIndex.load_or_build(tmp_path / "empty", tmp_path, embed=fake_embed)


# ---- tool, agent, routing -----------------------------------------------------


def test_tool_returns_passages_with_sources(index):
    out = search_music_knowledge.invoke({"question": "Kind of Blue trumpeter jazz album"})
    assert out["count"] >= 1
    top = out["results"][0]
    assert top["artist"] == "Miles Davis"
    assert top["source"] == "Source: Wikipedia, Miles Davis (https://en.wikipedia.org/wiki/Miles_Davis)"
    assert out["sources"][0] == top["source"]
    assert len(out["sources"]) == len(set(out["sources"]))  # each source listed once


def test_tool_with_nothing_relevant_returns_zero(index):
    assert search_music_knowledge.invoke({"question": "quantum chromodynamics lattice"})["count"] == 0


def test_tool_reports_missing_knowledge_base(tmp_path):
    set_index(None)
    import music_support.knowledge as k

    original = k.DOCS_DIR
    k.DOCS_DIR = tmp_path / "nothing"
    (tmp_path / "nothing").mkdir()
    try:
        out = search_music_knowledge.invoke({"question": "Miles Davis"})
    finally:
        k.DOCS_DIR = original
        set_index(None)
    assert out["count"] == 0 and "fetch_knowledge" in out.get("error", "")


def test_knowledge_agent_runs_the_search(index):
    llm = ScriptedModel(
        responses=[
            tool_call("search_music_knowledge", {"question": "Where are Iron Maiden from?"}),
            AIMessage(content="They formed in Leyton, East London. Source: Wikipedia, Iron Maiden"),
        ]
    )
    result = build_knowledge_agent(llm).invoke({"messages": [HumanMessage("Where are Iron Maiden from?")]})
    tool_text = next(m for m in result["messages"] if isinstance(m, ToolMessage)).content
    assert "Leyton" in tool_text and "Iron_Maiden" in tool_text


def test_supervisor_routes_background_questions_to_knowledge_agent(index):
    graph = build_supervisor(
        llm=ScriptedModel(responses=[tool_call("transfer_to_knowledge_agent", {}), AIMessage(content="final")]),
        catalog_llm=ScriptedModel(responses=[AIMessage(content="unused")]),
        invoice_llm=ScriptedModel(responses=[AIMessage(content="unused")]),
        knowledge_llm=ScriptedModel(
            responses=[
                tool_call("search_music_knowledge", {"question": "Miles Davis"}),
                AIMessage(content="jazz trumpeter"),
            ]
        ),
    )
    tracker = CallTracker(default_agent="app")
    graph.invoke(
        {"messages": [HumanMessage("Tell me about Miles Davis")], "is_verified": True, "customer_id": 1},
        config={"callbacks": [tracker]},
    )
    assert "knowledge_agent" in tracker.turn_agents
