"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def session_traces_in_tmp(tmp_path, monkeypatch):
    """Chat sessions write their trace files to a temporary folder, never trace_viewer/sessions."""
    import music_support.chat_session as chat_session

    monkeypatch.setattr(chat_session, "SESSION_TRACES", tmp_path / "sessions")
