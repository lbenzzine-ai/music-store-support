"""Tests for the 5 Music Catalog tools, against the real Chinook data."""

from music_support.tools.catalog import (
    CATALOG_TOOLS,
    get_albums_by_artist,
    get_best_selling_albums,
    get_songs_by_genre,
    get_track_details,
    get_tracks_by_artist,
    search_songs_by_title,
)


def test_six_catalog_tools():
    assert len(CATALOG_TOOLS) == 6


def test_albums_by_artist_exact_answer():
    out = get_albums_by_artist.invoke({"artist": "AC/DC"})
    assert out["count"] == 2
    assert {r["album"] for r in out["results"]} == {
        "For Those About To Rock We Salute You",
        "Let There Be Rock",
    }


def test_artist_match_is_case_insensitive():
    assert get_albums_by_artist.invoke({"artist": "ac/dc"})["count"] == 2


def test_unknown_artist_returns_zero_not_a_guess():
    out = get_albums_by_artist.invoke({"artist": "Taylor Swift"})
    assert out == {"count": 0, "results": []}


def test_tracks_by_artist_are_capped():
    out = get_tracks_by_artist.invoke({"artist": "Iron Maiden"})
    assert 0 < out["count"] <= 25


def test_genre_gives_one_song_per_artist():
    out = get_songs_by_genre.invoke({"genre": "Jazz", "limit": 10})
    artists = [r["artist"] for r in out["results"]]
    assert len(artists) == 10
    assert len(set(artists)) == len(artists)


def test_search_by_title_uses_the_data_not_memory():
    # Common knowledge says Black Sabbath, but in Chinook "Paranoid" is listed
    # under Ozzy Osbourne. The tools (and the agent) must report the data.
    out = search_songs_by_title.invoke({"title": "Paranoid"})
    assert out["count"] == 2
    assert {r["artist"] for r in out["results"]} == {"Ozzy Osbourne"}


def test_track_details():
    out = get_track_details.invoke({"track_id": 1})
    track = out["results"][0]
    assert track["track"] == "For Those About To Rock (We Salute You)"
    assert track["artist"] == "AC/DC"
    assert track["length"] == "5:43"
    assert track["price"] == 0.99


def test_missing_track_id_returns_zero():
    assert get_track_details.invoke({"track_id": 999999})["count"] == 0


def test_like_wildcard_is_treated_literally():
    assert get_albums_by_artist.invoke({"artist": "%"})["count"] == 0


def test_sql_injection_attempt_returns_nothing():
    out = search_songs_by_title.invoke({"title": "x' OR '1'='1"})
    assert out["count"] == 0


def test_blank_input_returns_zero():
    assert get_albums_by_artist.invoke({"artist": "   "})["count"] == 0


def test_best_selling_albums_from_purchase_data():
    out = get_best_selling_albums.invoke({"limit": 3})
    top = out["results"][0]
    assert (top["album"], top["artist"], top["tracks_sold"]) == ("Minha Historia", "Chico Buarque", 27)
    sold = [r["tracks_sold"] for r in out["results"]]
    assert sold == sorted(sold, reverse=True)
    assert "no listening data" in out["measured_by"]


def test_best_selling_albums_in_one_genre():
    out = get_best_selling_albums.invoke({"limit": 3, "genre": "jazz"})
    assert out["results"][0]["album"] == "Up An' Atom"
    assert out["results"][0]["artist"] == "Gene Krupa"


def test_best_selling_unknown_genre_returns_zero():
    assert get_best_selling_albums.invoke({"genre": "Polka"})["count"] == 0
