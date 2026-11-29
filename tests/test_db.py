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
