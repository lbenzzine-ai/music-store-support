"""Fetch Wikipedia pages for the artists the store stocks most (the RAG knowledge base).

Run once:  python scripts/fetch_knowledge.py
Takes 2-4 minutes. Needs internet access; no API key. Safe to rerun: artists
already fetched are kept, so a rerun only fetches what's missing. Use
--refresh to fetch everything again.

For the ~50 artists with the most tracks in the catalog, it finds the right
Wikipedia page (trying "X (band)", "X (musician)", "X (singer)", then "X"),
skips disambiguation pages and anything that isn't about music (Chinook also
lists TV shows such as Lost and The Office), keeps the article up to its
discography / references sections, and saves it as Markdown in
knowledge/wikipedia/ with its source URL and licence.

Wikipedia text is licensed CC BY-SA 4.0. Each file records its source, and
knowledge/wikipedia/ATTRIBUTION.md lists them all.
"""

import re
import sys
import time
import unicodedata
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from music_support.db import run_query  # noqa: E402

OUT_DIR = ROOT / "knowledge" / "wikipedia"
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "music-store-support-capstone/1.0 "
    "(educational project; https://github.com/lbenzzine-ai/music-store-support) python-requests"
}
DELAY_SECONDS = 1.0  # between requests: Wikipedia rate-limits fast callers (HTTP 429)
MAX_RETRIES = 5

TARGET_ARTISTS = 50
# Always fetched first, whatever their track count: the checks and the demo rely on them.
MUST_INCLUDE = ["AC/DC", "Black Sabbath", "Miles Davis", "Iron Maiden", "Queen", "Led Zeppelin"]
MAX_CHARS = 12_000
SKIP = {"Various Artists", "Lost", "The Office", "Heroes", "Battlestar Galactica", "Battlestar Galactica (Classic)"}
CUT_AT = (
    "== Discography",
    "== References",
    "== See also",
    "== Notes",
    "== External links",
    "== Further reading",
    "== Bibliography",
    "== Filmography",
    "== Awards and nominations",
)
MUSIC_WORDS = (
    "band",
    "singer",
    "musician",
    "rapper",
    "composer",
    "guitarist",
    "songwriter",
    "album",
    "group",
    "drummer",
    "pianist",
    "trumpeter",
    "music",
)


def api(**params) -> dict:
    """One Wikipedia API call, paced, retrying politely when rate-limited."""
    params |= {"format": "json", "formatversion": 2}
    for attempt in range(MAX_RETRIES):
        time.sleep(DELAY_SECONDS)
        response = requests.get(API, params=params, headers=HEADERS, timeout=30)
        if response.status_code in (429, 503) and attempt < MAX_RETRIES - 1:
            retry_after = response.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 5 * 2**attempt
            print(f"        rate-limited by Wikipedia, waiting {wait}s…")
            time.sleep(wait)
            continue
        response.raise_for_status()
        return response.json()
    raise requests.RequestException("still rate-limited after retries")


def find_page(artist: str) -> str | None:
    """Return the title of the artist's music page, or None."""
    candidates = [f"{artist} (band)", f"{artist} (musician)", f"{artist} (singer)", artist]
    data = api(
        action="query",
        titles="|".join(candidates),
        prop="pageprops|extracts",
        exintro=1,
        explaintext=1,
        exlimit="max",
        redirects=1,
    )
    pages = {p["title"]: p for p in data["query"]["pages"] if not p.get("missing")}
    redirects = {r["from"]: r["to"] for r in data["query"].get("redirects", [])}
    normalized = {n["from"]: n["to"] for n in data["query"].get("normalized", [])}
    for name in candidates:
        title = redirects.get(normalized.get(name, name), normalized.get(name, name))
        page = pages.get(title)
        if not page or "disambiguation" in page.get("pageprops", {}):
            continue
        intro = (page.get("extract") or "")[:1500].lower()
        if any(word in intro for word in MUSIC_WORDS):
            return title
    return None


def fetch_text(title: str) -> str:
    data = api(action="query", titles=title, prop="extracts", explaintext=1, exsectionformat="wiki", redirects=1)
    text = data["query"]["pages"][0].get("extract", "")
    cut = min((text.find(marker) for marker in CUT_AT if marker in text), default=len(text))
    text = re.sub(r"\n{3,}", "\n\n", text[:cut]).strip()
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit("\n", 1)[0]
    return text


def slug(name: str) -> str:
    """File name for an artist: 'Titãs' -> 'titas', "Guns N' Roses" -> 'guns-n-roses'."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


def write_attribution() -> int:
    """List EVERY page in the folder (not just this run's), as the CC BY-SA licence requires."""
    entries = []
    for page in sorted(OUT_DIR.glob("*.md")):
        if page.name == "ATTRIBUTION.md":
            continue
        meta = dict(
            line.split(": ", 1) for line in page.read_text(encoding="utf-8").split("---")[1].strip().splitlines()
        )
        entries.append(f"- {meta['artist']}: [{meta['title']}]({meta['url']})")
    lines = [
        "# Attribution",
        "",
        "The files in this folder contain text from Wikipedia, licensed under the",
        "[Creative Commons Attribution-ShareAlike 4.0 License](https://creativecommons.org/licenses/by-sa/4.0/).",
        "Text was trimmed (intro and main sections only). Sources:",
        "",
    ] + entries
    (OUT_DIR / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(entries)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artists = run_query(
        """
        SELECT ar.Name AS name, COUNT(t.TrackId) AS tracks
        FROM Artist ar
        JOIN Album al ON al.ArtistId = ar.ArtistId
        JOIN Track t  ON t.AlbumId   = al.AlbumId
        GROUP BY ar.ArtistId
        ORDER BY tracks DESC, ar.Name
        LIMIT 90
        """
    )
    for name in reversed(MUST_INCLUDE):
        artists = [{"name": name, "tracks": 0}] + [r for r in artists if r["name"] != name]
    saved, skipped = [], []
    for row in artists:
        if len(saved) >= TARGET_ARTISTS:
            break
        artist = row["name"]
        if artist in SKIP:
            skipped.append((artist, "not a music artist"))
            continue
        existing = OUT_DIR / f"{slug(artist)}.md"
        if existing.exists() and "--refresh" not in sys.argv:
            meta = dict(
                line.split(": ", 1)
                for line in existing.read_text(encoding="utf-8").split("---")[1].strip().splitlines()
            )
            saved.append(
                (artist, meta.get("title", artist), meta.get("url", ""), len(existing.read_text(encoding="utf-8")))
            )
            print(f"kept    {artist:<32} (already fetched)")
            continue
        try:
            title = find_page(artist)
            if not title:
                skipped.append((artist, "no music page found"))
                continue
            text = fetch_text(title)
        except requests.RequestException as error:
            skipped.append((artist, f"network error: {error}"))
            continue
        url = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
        header = (
            f"---\nartist: {artist}\ntitle: {title}\nurl: {url}\n"
            f"license: CC BY-SA 4.0\nretrieved: {date.today().isoformat()}\n---\n\n"
        )
        (OUT_DIR / f"{slug(artist)}.md").write_text(header + text + "\n", encoding="utf-8")
        saved.append((artist, title, url, len(text)))
        print(f"saved   {artist:<32} -> {title} ({len(text):,} chars)")

    write_attribution()

    for artist, reason in skipped:
        print(f"skipped {artist:<32} ({reason})")
    print(
        f"\nSaved {len(saved)} artists to {OUT_DIR.relative_to(ROOT)} "
        f"({sum(n for *_, n in saved):,} characters). Skipped {len(skipped)}."
    )


if __name__ == "__main__":
    main()
