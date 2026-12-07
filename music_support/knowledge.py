"""Music knowledge base: retrieval over Wikipedia artist pages (the RAG part).

Pipeline:
1. Load   knowledge/wikipedia/*.md (fetched by scripts/fetch_knowledge.py), each
          with its artist, title and source URL.
2. Chunk  each page into ~900-character pieces on paragraph boundaries, keeping
          the section heading, with a little overlap so facts aren't cut in half.
3. Embed  every chunk with OpenAI text-embedding-3-small. The vectors are cached in
          knowledge/index.npz + index.json and rebuilt only when the pages change.
4. Search embed the question and rank chunks by cosine similarity (plain NumPy).
          Chunks below MIN_SCORE are dropped: if nothing is similar enough, the
          search returns nothing and the agent says it doesn't know.

The embedding function can be swapped (tests use a tiny offline one).
"""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from music_support.config import EMBED_MODEL  # text-embedding-3-small unless OPENAI_EMBED_MODEL is set

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
DOCS_DIR = KNOWLEDGE_DIR / "wikipedia"

CHUNK_CHARS = 900
OVERLAP_CHARS = 150
MIN_SCORE = 0.40  # cosine similarity; tuned with scripts/knowledge_check.py
TOP_K = 4

Embedder = Callable[[list[str]], list[list[float]]]


@dataclass
class Chunk:
    artist: str
    title: str
    url: str
    section: str
    text: str

    def for_embedding(self) -> str:
        """Prefix the artist and section so a chunk like 'They formed in 1975' still
        carries who 'they' are."""
        return f"{self.artist} — {self.section}\n{self.text}"


# ---- loading and chunking -------------------------------------------------


def parse_document(raw: str) -> tuple[dict, str]:
    """Split a fetched page into its header fields and body."""
    meta, body = {}, raw
    if raw.startswith("---"):
        _, header, body = raw.split("---", 2)
        for line in header.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    return meta, body.strip()


def chunk_document(meta: dict, body: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[Chunk]:
    """Split one page into chunks of whole paragraphs, keeping each chunk's section."""
    chunks: list[Chunk] = []
    section, buffer = "Introduction", ""

    def flush():
        nonlocal buffer
        if buffer.strip():
            chunks.append(
                Chunk(meta.get("artist", ""), meta.get("title", ""), meta.get("url", ""), section, buffer.strip())
            )
            buffer = buffer[-overlap:] if overlap else ""

    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        heading = re.fullmatch(r"=+\s*(.+?)\s*=+", paragraph)
        if heading:
            flush()
            buffer = ""
            section = heading.group(1)
            continue
        if not paragraph:
            continue
        if len(buffer) + len(paragraph) > size and buffer:
            flush()
        buffer = f"{buffer}\n\n{paragraph}" if buffer else paragraph
        while len(buffer) > size * 1.5:  # a single very long paragraph
            cut = buffer.rfind(". ", 0, size) + 1
            if cut < size // 2:  # no sentence end in a sensible place: cut at the size
                cut = size
            piece, buffer = buffer[:cut], buffer[max(cut - overlap, 0) :]
            chunks.append(
                Chunk(meta.get("artist", ""), meta.get("title", ""), meta.get("url", ""), section, piece.strip())
            )
    flush()
    return chunks


def load_chunks(docs_dir: Path | None = None) -> list[Chunk]:
    docs_dir = docs_dir or DOCS_DIR
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name == "ATTRIBUTION.md":
            continue
        meta, body = parse_document(path.read_text(encoding="utf-8"))
        chunks += chunk_document(meta, body)
    return chunks


# ---- embeddings and the index ---------------------------------------------


def openai_embedder() -> Embedder:
    from langchain_openai import OpenAIEmbeddings

    from music_support.config import OPENAI_BASE_URL, require_api_key

    require_api_key()
    model = OpenAIEmbeddings(model=EMBED_MODEL, base_url=OPENAI_BASE_URL)
    return model.embed_documents


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class KnowledgeIndex:
    """Chunks plus their normalized embedding vectors, searchable by cosine similarity."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embed: Embedder, min_score: float = MIN_SCORE):
        self.chunks, self.vectors, self.embed = chunks, _normalize(np.asarray(vectors, dtype=np.float32)), embed
        self.min_score = min_score

    @classmethod
    def build(
        cls, chunks: list[Chunk], embed: Embedder, batch: int = 100, min_score: float = MIN_SCORE
    ) -> "KnowledgeIndex":
        vectors = []
        for i in range(0, len(chunks), batch):
            vectors += embed([c.for_embedding() for c in chunks[i : i + batch]])
        return cls(chunks, np.array(vectors, dtype=np.float32), embed, min_score)

    @classmethod
    def load_or_build(
        cls,
        docs_dir: Path | None = None,
        cache_dir: Path | None = None,
        embed: Embedder | None = None,
        min_score: float = MIN_SCORE,
    ):
        """Use the cached index if the pages haven't changed; otherwise embed and cache.

        The folders are looked up when called (not when this file loads), so tests
        can point them somewhere else.
        """
        docs_dir = docs_dir or DOCS_DIR
        cache_dir = cache_dir or KNOWLEDGE_DIR
        chunks = load_chunks(docs_dir)
        if not chunks:
            raise FileNotFoundError(f"No knowledge pages in {docs_dir}. Run: python scripts/fetch_knowledge.py")
        embed = embed or openai_embedder()
        fingerprint = hashlib.sha256(
            (EMBED_MODEL + "".join(c.for_embedding() for c in chunks)).encode("utf-8")
        ).hexdigest()
        vectors_path, meta_path = cache_dir / "index.npz", cache_dir / "index.json"
        if vectors_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fingerprint:
                return cls(chunks, np.load(vectors_path)["vectors"], embed, min_score)
        index = cls.build(chunks, embed, min_score=min_score)
        np.savez_compressed(vectors_path, vectors=index.vectors)
        meta_path.write_text(
            json.dumps({"fingerprint": fingerprint, "model": EMBED_MODEL, "chunks": len(chunks)}), encoding="utf-8"
        )
        return index

    def search(self, question: str, k: int = TOP_K, min_score: float | None = None) -> list[dict]:
        """The k most similar chunks scoring at least min_score, best first."""
        min_score = self.min_score if min_score is None else min_score
        query = _normalize(np.asarray(self.embed([question]), dtype=np.float32))[0]
        scores = self.vectors @ query
        best = np.argsort(-scores)[:k]
        return [{**asdict(self.chunks[i]), "score": round(float(scores[i]), 3)} for i in best if scores[i] >= min_score]


_index: KnowledgeIndex | None = None


def get_index() -> KnowledgeIndex:
    """The shared index, loaded (or built) on first use."""
    global _index
    if _index is None:
        _index = KnowledgeIndex.load_or_build()
    return _index


def set_index(index: KnowledgeIndex | None) -> None:
    """Swap the shared index (tests use a small offline one)."""
    global _index
    _index = index
