"""Tests for the customer lookup behind identity verification (no LLM involved)."""

from music_support.verification import find_customer, normalize_email, normalize_phone

LUIS = {"customer_id": 1, "first_name": "Luís", "last_name": "Gonçalves"}


def test_normalizers():
    assert normalize_phone("+1 (555) 123-4567") == "15551234567"
    assert normalize_email("  Luis@Example.COM ") == "luis@example.com"


def test_find_by_customer_id():
    assert find_customer("1") == LUIS
    assert find_customer("  1 ") == LUIS


def test_find_by_email_is_case_insensitive():
    assert find_customer("luisg@embraer.com.br") == LUIS
    assert find_customer("  LuisG@Embraer.COM.br ") == LUIS


def test_find_by_phone_in_any_format():
    assert find_customer("+55 (12) 3923-5555") == LUIS
    assert find_customer("551239235555") == LUIS
    assert find_customer("+55-12-3923-5555") == LUIS


def test_phone_without_country_code():
    assert find_customer("(12) 3923-5555") == LUIS


def test_unknown_inputs_return_none():
    assert find_customer("999") is None
    assert find_customer("nobody@example.com") is None
    assert find_customer("+1 (000) 000-0000") is None


def test_blank_or_too_short_returns_none():
    assert find_customer("") is None
    assert find_customer("   ") is None
    assert find_customer("12-34") is None


def test_injection_attempts_return_none():
    assert find_customer("' OR '1'='1") is None
    assert find_customer("x@y.com' OR '1'='1") is None
