"""Chinook database loader: in-memory SQLite through SQLAlchemy.

TODO (week 1, Sat): download the Chinook SQL script, load it into an in-memory
SQLite engine, and expose a single shared engine.

Rule for the whole project: every query uses sqlalchemy.text() with bound
parameters. No f-strings or string concatenation in SQL.
"""

from sqlalchemy import Engine

_engine: Engine | None = None


def get_engine() -> Engine:
    """Return the shared in-memory engine, loading Chinook on first use."""
    raise NotImplementedError("Chinook loader is a week 1 Saturday task.")
