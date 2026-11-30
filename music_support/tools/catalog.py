"""Music Catalog tools (6).

Every tool:
- uses run_query() with :parameters (never f-strings or string concatenation)
- returns {"count": n, "results": [...]}, so "no results" is explicit (count 0)
  and the agent can say so honestly instead of guessing
- caps how many rows it returns, so one question can't flood the model
"""

from langchain_core.tools import tool

from music_support.db import run_query

MAX_ROWS = 25


def _like_pattern(text: str) -> str:
    """Turn user text into a safe 'contains' pattern for SQL LIKE.

    % and _ are LIKE wildcards. Escaping them means a user typing "%" searches
    for a literal percent sign instead of matching every row.
    """
    escaped = text.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _result(rows: list[dict]) -> dict:
    return {"count": len(rows), "results": rows}


@tool
def get_albums_by_artist(artist: str) -> dict:
    """List the albums by an artist. Partial, case-insensitive name match (e.g. "ac/dc")."""
    if not artist.strip():
        return _result([])
    rows = run_query(
        """
        SELECT ar.Name AS artist, al.Title AS album
        FROM Album al
        JOIN Artist ar ON ar.ArtistId = al.ArtistId
        WHERE ar.Name LIKE :pattern ESCAPE '\\'
        ORDER BY ar.Name, al.Title
        LIMIT :limit
        """,
        {"pattern": _like_pattern(artist), "limit": MAX_ROWS},
    )
    return _result(rows)


@tool
def get_tracks_by_artist(artist: str) -> dict:
    """List tracks by an artist, with their album. Partial, case-insensitive name match."""
    if not artist.strip():
        return _result([])
    rows = run_query(
        """
        SELECT ar.Name AS artist, t.Name AS track, al.Title AS album
        FROM Track t
        JOIN Album al  ON al.AlbumId  = t.AlbumId
        JOIN Artist ar ON ar.ArtistId = al.ArtistId
        WHERE ar.Name LIKE :pattern ESCAPE '\\'
        ORDER BY ar.Name, al.Title, t.TrackId
        LIMIT :limit
        """,
        {"pattern": _like_pattern(artist), "limit": MAX_ROWS},
    )
    return _result(rows)


@tool
def get_songs_by_genre(genre: str, limit: int = 10) -> dict:
    """Recommend songs in a genre (e.g. "Jazz", "Rock"), at most one song per artist.

    One song per artist gives variety: without it, a genre search returns many
    tracks from the same artist.
    """
    if not genre.strip():
        return _result([])
    limit = max(1, min(int(limit), MAX_ROWS))
    rows = run_query(
        """
        WITH ranked AS (
            SELECT t.Name AS track, ar.Name AS artist, al.Title AS album, g.Name AS genre,
                   ROW_NUMBER() OVER (PARTITION BY ar.ArtistId ORDER BY t.TrackId) AS pick
            FROM Track t
            JOIN Genre g   ON g.GenreId   = t.GenreId
            JOIN Album al  ON al.AlbumId  = t.AlbumId
            JOIN Artist ar ON ar.ArtistId = al.ArtistId
            WHERE g.Name LIKE :pattern ESCAPE '\\'
        )
        SELECT track, artist, album, genre
        FROM ranked
        WHERE pick = 1
        ORDER BY artist
        LIMIT :limit
        """,
        {"pattern": _like_pattern(genre), "limit": limit},
    )
    return _result(rows)


@tool
def search_songs_by_title(title: str) -> dict:
    """Find songs whose title contains the given words, with artist and album."""
    if not title.strip():
        return _result([])
    rows = run_query(
        """
        SELECT t.TrackId AS track_id, t.Name AS track, ar.Name AS artist, al.Title AS album
        FROM Track t
        JOIN Album al  ON al.AlbumId  = t.AlbumId
        JOIN Artist ar ON ar.ArtistId = al.ArtistId
        WHERE t.Name LIKE :pattern ESCAPE '\\'
        ORDER BY t.Name, ar.Name
        LIMIT :limit
        """,
        {"pattern": _like_pattern(title), "limit": MAX_ROWS},
    )
    return _result(rows)


@tool
def get_track_details(track_id: int) -> dict:
    """Full details for one track by its ID: artist, album, genre, composer, length, price."""
    rows = run_query(
        """
        SELECT t.TrackId AS track_id, t.Name AS track, ar.Name AS artist, al.Title AS album,
               g.Name AS genre, t.Composer AS composer,
               printf('%d:%02d', t.Milliseconds / 60000, (t.Milliseconds / 1000) % 60) AS length,
               t.UnitPrice AS price
        FROM Track t
        JOIN Album al  ON al.AlbumId  = t.AlbumId
        JOIN Artist ar ON ar.ArtistId = al.ArtistId
        LEFT JOIN Genre g ON g.GenreId = t.GenreId
        WHERE t.TrackId = :track_id
        """,
        {"track_id": int(track_id)},
    )
    return _result(rows)


@tool
def get_best_selling_albums(limit: int = 10, genre: str = "") -> dict:
    """The store's best-selling albums, measured by how many of their tracks customers bought.

    Use for "most popular", "best-selling" or "top" albums. Optionally limit to one
    genre (e.g. "Jazz"). This is purchase data: the store has no listening or play counts.
    """
    limit = max(1, min(int(limit), MAX_ROWS))
    genre = (genre or "").strip()
    rows = run_query(
        """
        SELECT al.Title AS album, ar.Name AS artist,
               SUM(il.Quantity) AS tracks_sold,
               ROUND(SUM(il.UnitPrice * il.Quantity), 2) AS revenue
        FROM InvoiceLine il
        JOIN Track t   ON t.TrackId   = il.TrackId
        JOIN Album al  ON al.AlbumId  = t.AlbumId
        JOIN Artist ar ON ar.ArtistId = al.ArtistId
        LEFT JOIN Genre g ON g.GenreId = t.GenreId
        WHERE (:genre IS NULL OR g.Name LIKE :genre ESCAPE '\\')
        GROUP BY al.AlbumId
        ORDER BY tracks_sold DESC, revenue DESC, al.Title
        LIMIT :limit
        """,
        {"genre": _like_pattern(genre) if genre else None, "limit": limit},
    )
    result = _result(rows)
    result["measured_by"] = "tracks purchased (the store has no listening data)"
    return result


CATALOG_TOOLS = [
    get_albums_by_artist,
    get_tracks_by_artist,
    get_songs_by_genre,
    search_songs_by_title,
    get_track_details,
    get_best_selling_albums,
]
