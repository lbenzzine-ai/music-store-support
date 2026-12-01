"""Music knowledge tool: semantic search over the Wikipedia artist pages (RAG)."""

from langchain_core.tools import tool

from music_support.knowledge import get_index

EXCERPT_CHARS = 700


def source_line(title: str, url: str) -> str:
    """The exact citation the agent copies into its answer."""
    return f"Source: Wikipedia, {title} ({url})"


@tool
def search_music_knowledge(question: str) -> dict:
    """Search background knowledge about artists and bands (history, members, origins,
    style, famous works) from their Wikipedia pages. Returns the most relevant passages
    and a "sources" list of ready-made citation lines. "count": 0 means nothing relevant
    was found."""
    if not question.strip():
        return {"count": 0, "results": [], "sources": []}
    try:
        hits = get_index().search(question)
    except FileNotFoundError as error:
        return {"count": 0, "results": [], "sources": [], "error": str(error)}
    results = [
        {
            "artist": h["artist"],
            "section": h["section"],
            "text": h["text"][:EXCERPT_CHARS],
            "relevance": h["score"],
            "source": source_line(h["title"], h["url"]),
        }
        for h in hits
    ]
    sources = list(dict.fromkeys(r["source"] for r in results))  # unique, best first
    return {"count": len(results), "results": results, "sources": sources}


KNOWLEDGE_TOOLS = [search_music_knowledge]
