"""Tests for the Chinook loader. The first run downloads the database (~1 MB)."""

from music_support.db import get_engine, run_query, table_counts


def test_expected_row_counts():
    counts = table_counts()
    assert counts["Customer"] == 59
    assert counts["Track"] == 3503
    assert counts["Artist"] == 275
    assert counts["Genre"] == 25


def test_engine_is_shared():
    assert get_engine() is get_engine()


def test_parameterized_query_finds_artist():
    rows = run_query("SELECT Name FROM Artist WHERE Name = :name", {"name": "AC/DC"})
    assert rows == [{"Name": "AC/DC"}]


def test_sql_injection_is_treated_as_plain_text():
    attack = "x' OR '1'='1"
    rows = run_query("SELECT Name FROM Artist WHERE Name = :name", {"name": attack})
    assert rows == []


def test_parallel_queries_share_the_connection_safely():
    """Agents can run tool calls in parallel threads; all of them share one SQLite
    connection. Without the lock in run_query this failed with
    'InterfaceError: bad parameter or other API misuse'."""
    from concurrent.futures import ThreadPoolExecutor

    def lookup(i: int) -> int:
        genre = "Classical" if i % 2 else "Rock"
        rows = run_query(
            "SELECT t.Name FROM Track t JOIN Genre g ON g.GenreId = t.GenreId WHERE g.Name LIKE :pattern LIMIT :limit",
            {"pattern": f"%{genre}%", "limit": 5},
        )
        return len(rows)

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(lookup, range(300)))
    assert counts == [5] * 300
