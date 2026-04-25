"""
Unit tests for the ingestion submodule.
Covers: models, spotify_client, lastfm_client, musicbrainz_client.
All external API calls are mocked — no network access or API keys required.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import requests
import musicbrainzngs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── models ────────────────────────────────────────────────────────────────────

from ingestion.models import Song

_BASE = dict(
    id=1, title="Test Track", artist="Test Artist",
    genre="pop", mood="happy",
    energy=0.8, tempo_bpm=120.0, valence=0.9,
    danceability=0.7, acousticness=0.1,
)


class TestSong:
    def test_new_fields_default_correctly(self):
        song = Song(**_BASE)
        assert song.instrumentalness  == 0.0
        assert song.speechiness       == 0.0
        assert song.artist_genres     == []
        assert song.album_label       is None
        assert song.available_markets == []
        assert song.release_date      == ""
        assert song.lastfm_tags       == []
        assert song.mb_area           is None
        assert song.mb_begin_area     is None

    def test_all_fields_set(self):
        song = Song(
            **_BASE,
            instrumentalness=0.3,
            artist_genres=["k-pop", "pop"],
            album_label="SM Entertainment",
            available_markets=["KR", "US"],
            release_date="2023-01-01",
            lastfm_tags=["k-pop", "dance"],
            mb_area="Seoul, KR",
            mb_begin_area="Seoul, KR",
        )
        assert song.artist_genres == ["k-pop", "pop"]
        assert song.album_label   == "SM Entertainment"
        assert song.mb_area       == "Seoul, KR"

    def test_to_dict_has_all_keys(self):
        d = Song(**_BASE).to_dict()
        for key in (
            "id", "title", "artist", "genre", "mood",
            "energy", "tempo_bpm", "valence", "danceability", "acousticness",
            "instrumentalness", "speechiness", "artist_genres",
            "album_label", "available_markets", "release_date",
            "lastfm_tags", "mb_area", "mb_begin_area",
        ):
            assert key in d, f"to_dict() missing key: {key}"

    def test_to_dict_values_match_fields(self):
        d = Song(**_BASE, mb_area="Lagos, NG", lastfm_tags=["afrobeats"]).to_dict()
        assert d["mb_area"]     == "Lagos, NG"
        assert d["lastfm_tags"] == ["afrobeats"]
        assert d["energy"]      == 0.8


# ── spotify_client ────────────────────────────────────────────────────────────

from ingestion.spotify_client import _chunks, fetch_tracks, fetch_playlist


class TestChunks:
    def test_even_split(self):
        assert list(_chunks([1, 2, 3, 4], 2)) == [[1, 2], [3, 4]]

    def test_uneven_split(self):
        assert list(_chunks([1, 2, 3], 2)) == [[1, 2], [3]]

    def test_empty_list(self):
        assert list(_chunks([], 3)) == []

    def test_chunk_larger_than_list(self):
        assert list(_chunks([1, 2], 10)) == [[1, 2]]


_MOCK_TRACK = {
    "id": "track123",
    "name": "Mock Song",
    "artists": [{"id": "artist123", "name": "Mock Artist"}],
    "album": {"id": "album123", "release_date": "2022-06-01"},
    "available_markets": ["US", "KR"],
}
_MOCK_ARTIST   = {"id": "artist123", "genres": ["pop", "k-pop"]}
_MOCK_ALBUM    = {"id": "album123", "label": "Mock Label"}
_MOCK_FEATURES = {
    "id": "track123", "energy": 0.8, "valence": 0.7,
    "tempo": 128.0, "danceability": 0.65,
    "acousticness": 0.1, "instrumentalness": 0.0, "speechiness": 0.05,
}


def _make_mock_sp() -> MagicMock:
    sp = MagicMock()
    sp.tracks.return_value         = {"tracks": [_MOCK_TRACK]}
    sp.artists.return_value        = {"artists": [_MOCK_ARTIST]}
    sp.albums.return_value         = {"albums": [_MOCK_ALBUM]}
    sp.audio_features.return_value = [_MOCK_FEATURES]
    return sp


class TestFetchTracks:
    def test_returns_one_record_per_track(self):
        with patch("ingestion.spotify_client._get_client", return_value=_make_mock_sp()):
            result = fetch_tracks(["track123"])
        assert len(result) == 1

    def test_record_field_values(self):
        with patch("ingestion.spotify_client._get_client", return_value=_make_mock_sp()):
            r = fetch_tracks(["track123"])[0]
        assert r["track_id"]          == "track123"
        assert r["title"]             == "Mock Song"
        assert r["artist"]            == "Mock Artist"
        assert r["tempo_bpm"]         == 128.0      # Spotify "tempo" renamed to tempo_bpm
        assert r["artist_genres"]     == ["pop", "k-pop"]
        assert r["album_label"]       == "Mock Label"
        assert r["available_markets"] == ["US", "KR"]

    def test_skips_track_with_no_audio_features(self):
        sp = _make_mock_sp()
        sp.audio_features.return_value = [None]
        with patch("ingestion.spotify_client._get_client", return_value=sp):
            assert fetch_tracks(["track123"]) == []

    def test_empty_input_returns_empty(self):
        sp = _make_mock_sp()
        sp.tracks.return_value = {"tracks": []}
        with patch("ingestion.spotify_client._get_client", return_value=sp):
            assert fetch_tracks([]) == []


class TestFetchPlaylist:
    def test_single_page_returns_tracks(self):
        sp = _make_mock_sp()
        sp.playlist_tracks.return_value = {
            "items": [{"track": {"id": "track123"}}],
            "next": None,
        }
        with patch("ingestion.spotify_client._get_client", return_value=sp):
            result = fetch_playlist("playlist123")
        assert len(result) == 1
        assert result[0]["track_id"] == "track123"

    def test_pagination_fetches_multiple_pages(self):
        sp = _make_mock_sp()
        sp.playlist_tracks.side_effect = [
            {"items": [{"track": {"id": "track123"}}], "next": "page2"},
            {"items": [{"track": {"id": "track456"}}], "next": None},
        ]
        with patch("ingestion.spotify_client._get_client", return_value=sp):
            fetch_playlist("playlist123")
        assert sp.playlist_tracks.call_count == 2

    def test_skips_items_with_no_track_id(self):
        sp = _make_mock_sp()
        sp.playlist_tracks.return_value = {
            "items": [{"track": None}, {"track": {"id": None}}],
            "next": None,
        }
        sp.tracks.return_value = {"tracks": []}
        with patch("ingestion.spotify_client._get_client", return_value=sp):
            assert fetch_playlist("playlist123") == []


# ── lastfm_client ─────────────────────────────────────────────────────────────

from ingestion.lastfm_client import fetch_tags


def _mock_lastfm_response(tags: list, error: bool = False) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = (
        {"error": 6, "message": "Track not found"}
        if error
        else {"toptags": {"tag": [{"name": t, "count": 100} for t in tags]}}
    )
    return resp


class TestFetchTags:
    def test_returns_up_to_5_tags(self):
        tags = ["K-Pop", "Dance Pop", "KPOP", "Girl Group", "Korean", "Extra"]
        with patch("requests.get", return_value=_mock_lastfm_response(tags)):
            assert len(fetch_tags("BLACKPINK", "Pink Venom")) == 5

    def test_tags_are_lowercased(self):
        with patch("requests.get", return_value=_mock_lastfm_response(["K-Pop", "DANCE"])):
            result = fetch_tags("Artist", "Track")
        assert all(t == t.lower() for t in result)

    def test_fewer_than_5_tags_available(self):
        with patch("requests.get", return_value=_mock_lastfm_response(["indie", "folk"])):
            assert fetch_tags("Artist", "Track") == ["indie", "folk"]

    def test_track_not_found_returns_empty(self):
        with patch("requests.get", return_value=_mock_lastfm_response([], error=True)):
            assert fetch_tags("Unknown", "Unknown") == []

    def test_network_error_returns_empty(self):
        with patch("requests.get", side_effect=requests.RequestException("timeout")):
            assert fetch_tags("Artist", "Track") == []

    def test_empty_tag_list_returns_empty(self):
        with patch("requests.get", return_value=_mock_lastfm_response([])):
            assert fetch_tags("Artist", "Track") == []


# ── musicbrainz_client ────────────────────────────────────────────────────────

from ingestion.musicbrainz_client import _format_area, fetch_artist_origin


class TestFormatArea:
    def test_country_level_iso_3166_1(self):
        assert _format_area({"name": "United States", "iso-3166-1-code-list": ["US"]}) == "United States, US"

    def test_city_level_iso_3166_2(self):
        # "KR-11" → extract "KR" as country code
        assert _format_area({"name": "Seoul", "iso-3166-2-code-list": ["KR-11"]}) == "Seoul, KR"

    def test_no_iso_code_returns_name_only(self):
        # Country unknown to our code — LLM infers from other signals
        assert _format_area({"name": "Atlanta"}) == "Atlanta"

    def test_none_input_returns_none(self):
        assert _format_area(None) is None

    def test_empty_dict_returns_none(self):
        assert _format_area({}) is None

    def test_empty_name_returns_none(self):
        assert _format_area({"name": ""}) is None


class TestFetchArtistOrigin:
    def test_successful_lookup(self):
        mock_result = {"artist-list": [{
            "area":       {"name": "Seoul", "iso-3166-2-code-list": ["KR-11"]},
            "begin-area": {"name": "Seoul", "iso-3166-2-code-list": ["KR-11"]},
        }]}
        with patch("musicbrainzngs.search_artists", return_value=mock_result):
            assert fetch_artist_origin("BTS") == {"area": "Seoul, KR", "begin_area": "Seoul, KR"}

    def test_no_results_returns_empty(self):
        with patch("musicbrainzngs.search_artists", return_value={"artist-list": []}):
            assert fetch_artist_origin("Unknown XYZ") == {"area": None, "begin_area": None}

    def test_web_service_error_returns_empty(self):
        with patch("musicbrainzngs.search_artists",
                   side_effect=musicbrainzngs.WebServiceError("503")):
            assert fetch_artist_origin("Artist") == {"area": None, "begin_area": None}

    def test_artist_with_no_area_fields(self):
        with patch("musicbrainzngs.search_artists", return_value={"artist-list": [{}]}):
            result = fetch_artist_origin("Artist")
        assert result["area"]       is None
        assert result["begin_area"] is None
