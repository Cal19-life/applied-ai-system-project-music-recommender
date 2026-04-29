"""
Integration tests for the full music recommender pipeline.

Uses REAL API calls to Spotify, Last.fm, MusicBrainz, and Gemini.
These tests are intentionally slow (~30–90s) and require valid API keys in config.py.

Only the first N_TEST_TRACKS from the playlist are fetched so runtime stays bounded
regardless of playlist size. Track IDs are fetched via a lightweight playlist page
call, then passed directly to fetch_tracks() to avoid fetching the full playlist.

Playlist used: 6lMnWovid7sxL8xFG122qm
Run with: pytest tests/test_integration.py -v
"""

import sys
from pathlib import Path

import pytest
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET
from ingestion.spotify_client import fetch_tracks
from labeling.llm_labeler import label_songs
from labeling.vector_builder import build_vectors, TrackVector
from recommender.matcher import score_tracks
from recommender.output import rank_tracks, print_recommendations
from recommender.user_input import UserPreferenceVector
from main import _enrich_batch

PLAYLIST_ID   = "6frIaSDTvbcRKh2chRX6rk" # Chill Energy up
N_TEST_TRACKS = 5

# Hardcoded preference vector — avoids interactive input() during test runs
_PREF = UserPreferenceVector(
    music_style="bubble pop",
    geo_origin="Seoul, KR",
    scene_era="3rd-gen kpop",
    community_context="kpop stan",
    energy=0.8,
    valence=0.9,
    tempo_min=0.4,
    tempo_max=0.7,
    danceability=0.8,
    acousticness=0.1,
)


def _fetch_first_n_track_ids(playlist_id: str, n: int) -> list[str]:
    """Fetch just the first n track IDs from a playlist (one lightweight API call)."""
    auth = SpotifyClientCredentials(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
    )
    sp = spotipy.Spotify(auth_manager=auth)
    page = sp.playlist_tracks(
        playlist_id,
        fields="items(track(id))",
        limit=n,
        offset=0,
    )
    return [
        item["track"]["id"]
        for item in page.get("items", [])
        if item.get("track") and item["track"].get("id")
    ]


# ── Module-scoped fixture: run the pipeline once, share across all tests ──────

@pytest.fixture(scope="module")
def pipeline():
    """
    Run the full pipeline on the first N_TEST_TRACKS from the playlist.
    Module-scoped so all API calls happen once per test session.
    """
    track_ids = _fetch_first_n_track_ids(PLAYLIST_ID, N_TEST_TRACKS)
    assert track_ids, "No track IDs returned — check playlist ID and Spotify API key."

    raw_tracks = fetch_tracks(track_ids)
    assert raw_tracks, "fetch_tracks returned no results — check audio features availability."

    songs        = _enrich_batch(raw_tracks)
    genre_vectors = label_songs(songs)
    track_vectors = build_vectors(songs, genre_vectors)
    scored        = score_tracks(_PREF, track_vectors)
    ranked        = rank_tracks(scored)

    return {
        "track_ids":    track_ids,
        "raw_tracks":   raw_tracks,
        "songs":        songs,
        "track_vectors": track_vectors,
        "scored":       scored,
        "ranked":       ranked,
    }


# ── Stage 1: Spotify ingestion ────────────────────────────────────────────────

class TestSpotifyIngestion:
    def test_fetches_expected_number_of_tracks(self, pipeline):
        assert len(pipeline["raw_tracks"]) == N_TEST_TRACKS

    def test_raw_tracks_have_required_fields(self, pipeline):
        required = {"track_id", "title", "artist", "energy", "valence",
                    "tempo_bpm", "danceability", "acousticness", "instrumentalness"}
        for t in pipeline["raw_tracks"]:
            assert required.issubset(t.keys()), f"Missing fields in track: {t.get('title')}"

    def test_numeric_fields_are_in_range(self, pipeline):
        for t in pipeline["raw_tracks"]:
            assert 0.0 <= t["energy"]      <= 1.0
            assert 0.0 <= t["valence"]     <= 1.0
            assert 0.0 <= t["danceability"] <= 1.0


# ── Stage 1 enrichment: Last.fm + MusicBrainz ─────────────────────────────────

class TestEnrichment:
    def test_one_song_per_raw_track(self, pipeline):
        assert len(pipeline["songs"]) == len(pipeline["raw_tracks"])

    def test_songs_have_lastfm_tags_field(self, pipeline):
        for song in pipeline["songs"]:
            assert isinstance(song.lastfm_tags, list)

    def test_songs_have_mb_fields(self, pipeline):
        for song in pipeline["songs"]:
            assert song.mb_area is None or isinstance(song.mb_area, str)
            assert song.mb_begin_area is None or isinstance(song.mb_begin_area, str)


# ── Stage 2: LLM labeling + vector building ───────────────────────────────────

class TestLabelingAndVectors:
    def test_one_track_vector_per_song(self, pipeline):
        assert len(pipeline["track_vectors"]) == len(pipeline["songs"])

    def test_track_vectors_are_correct_type(self, pipeline):
        for tv in pipeline["track_vectors"]:
            assert isinstance(tv, TrackVector)

    def test_categorical_fields_are_non_empty_strings(self, pipeline):
        for tv in pipeline["track_vectors"]:
            assert isinstance(tv.music_style, str) and tv.music_style
            assert isinstance(tv.geo_origin,  str) and tv.geo_origin
            assert isinstance(tv.scene_era,   str) and tv.scene_era
            assert isinstance(tv.community_context, str) and tv.community_context

    def test_numeric_fields_in_valid_range(self, pipeline):
        for tv in pipeline["track_vectors"]:
            assert 0.0 <= tv.energy      <= 1.0
            assert 0.0 <= tv.valence     <= 1.0
            assert 0.0 <= tv.tempo_norm  <= 1.0
            assert 0.0 <= tv.danceability <= 1.0
            assert 0.0 <= tv.acousticness <= 1.0


# ── Stage 3: Scoring + ranking ────────────────────────────────────────────────

class TestScoringAndRanking:
    def test_one_scored_result_per_track(self, pipeline):
        assert len(pipeline["scored"]) == len(pipeline["track_vectors"])

    def test_scores_are_floats_in_range(self, pipeline):
        for _, score, _ in pipeline["scored"]:
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0

    def test_dim_scores_have_all_expected_keys(self, pipeline):
        expected = {"music_style", "scene_era", "geo_origin", "community_context", "numeric_features"}
        for _, _, dims in pipeline["scored"]:
            assert expected.issubset(dims.keys())

    def test_ranked_sorted_descending(self, pipeline):
        scores = [s for _, s, _ in pipeline["ranked"]]
        assert scores == sorted(scores, reverse=True)

    def test_print_recommendations_runs_without_error(self, pipeline, capsys):
        print_recommendations(pipeline["ranked"])
        out = capsys.readouterr().out
        assert "Recommendations" in out
