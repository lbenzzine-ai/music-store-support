"""Chinook database loader: in-memory SQLite through SQLAlchemy.

How it works
------------
1. The first time, the Chinook SQL script is downloaded from GitHub and cached
   in data/Chinook_Sqlite.sql (git-ignored), so later runs work offline.
2. The script is run into ONE in-memory SQLite connection.
3. A SQLAlchemy engine wraps that connection with StaticPool, so every part of
   the app (agents, tools, Gradio threads) sees the same database.

Rule for the whole project: every query uses sqlalchemy.text() with bound
parameters (:name). Never build SQL with f-strings or string concatenation.

Check it from the command line:
    python -m music_support.db
"""

import sqlite3
import threading
from pathlib import Path
from typing import Any

import requests
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.pool import StaticPool

from music_support.config import CHINOOK_URL

CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "Chinook_Sqlite.sql"

_engine: Engine | None = None

# All queries share ONE SQLite connection, and the agents can run tool calls in
# parallel threads (e.g. two genre lookups in one turn). A sqlite3 connection must
# not be used by two threads at once, so every query takes this lock.
_lock = threading.RLock()


def _load_script() -> str:
    """Return the Chinook SQL script, downloading and caching it if needed."""
    if not CACHE_PATH.exists():
        response = requests.get(CHINOOK_URL, timeout=60)
        response.raise_for_status()
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_bytes(response.content)
    # utf-8-sig strips the byte-order mark the file starts with.
    return CACHE_PATH.read_bytes().decode("utf-8-sig")


def get_engine() -> Engine:
    """Return the shared in-memory engine, loading Chinook on first use."""
    global _engine
    with _lock:
        if _engine is None:
            connection = sqlite3.connect(":memory:", check_same_thread=False)
            connection.executescript(_load_script())
            _engine = create_engine(
                "sqlite://",
                creator=lambda: connection,
                poolclass=StaticPool,
            )
        return _engine


def run_query(sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run a parameterized query and return rows as dictionaries.

    Example:
        run_query("SELECT Name FROM Artist WHERE Name LIKE :pattern",
                  {"pattern": "%Miles%"})
    """
    with _lock, get_engine().connect() as conn:
        result = conn.execute(text(sql), params or {})
        return [dict(row) for row in result.mappings()]


def table_counts() -> dict[str, int]:
    """Row counts for the main tables, used to check the load worked."""
    tables = ["Artist", "Album", "Track", "Genre", "Customer", "Invoice", "InvoiceLine", "Employee"]
    # Table names come from the fixed list above, never from user input.
    return {t: run_query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"] for t in tables}


if __name__ == "__main__":
    for table, count in table_counts().items():
        print(f"{table:<12} {count:>6}")
