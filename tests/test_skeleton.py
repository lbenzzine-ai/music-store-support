"""Starter tests: prove the package imports and the small helpers work."""

from music_support.memory import merge_preferences
from music_support.verification import normalize_email, normalize_phone


def test_package_imports():
    import music_support.graph  # noqa: F401
    import music_support.state  # noqa: F401


def test_phone_normalization():
    assert normalize_phone("+1 (555) 123-4567") == "15551234567"


def test_email_normalization():
    assert normalize_email("  Luis@Example.COM ") == "luis@example.com"


def test_preferences_never_overwritten():
    merged = merge_preferences({"jazz"}, {"rock"})
    assert merged == {"jazz", "rock"}
