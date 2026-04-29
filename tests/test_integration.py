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
from ingestion.models import Song
from labeling.llm_labeler import label_songs
from labeling.vector_builder import build_vectors, TrackVector
from recommender.matcher import score_tracks
from recommender.output import rank_tracks, print_recommendations
from recommender.user_input import UserPreferenceVector
from main import _enrich_batch

PLAYLIST_ID   = "6frIaSDTvbcRKh2chRX6rk"  # Chill Energy up
N_TEST_TRACKS = 5

# ── Hardcoded fake songs (no ingestion API calls required) ────────────────────
# Realistic metadata for 3 well-known tracks; last.fm tags and MusicBrainz
# fields are hand-written to stand in for what the APIs would return.

_FAKE_SONGS = [
    Song(
        id="7qiZfU4dY1lWllzX7mPBI3",
        title="Shape of You",
        artist="Ed Sheeran",
        genre="", mood="",
        energy=0.93, tempo_bpm=96.0, valence=0.93,
        danceability=0.825, acousticness=0.581,
        instrumentalness=0.0, speechiness=0.081,
        artist_genres=["pop", "uk pop", "singer-songwriter"],
        album_label="Asylum Records UK",
        available_markets=["US", "GB", "AU", "CA"],
        release_date="2017-01-06",
        lastfm_tags=["pop", "british", "singer-songwriter", "2010s", "mainstream radio"],
        mb_area="London, UK",
        mb_begin_area="Halifax, UK",
    ),
    Song(
        id="1xznGGDl5K4JlKHFHCCIgI",
        title="HUMBLE.",
        artist="Kendrick Lamar",
        genre="", mood="",
        energy=0.621, tempo_bpm=150.0, valence=0.421,
        danceability=0.904, acousticness=0.000234,
        instrumentalness=0.0, speechiness=0.102,
        artist_genres=["conscious hip hop", "gangster rap", "hip hop", "west coast rap"],
        album_label="Top Dawg Entertainment",
        available_markets=["US", "CA", "GB"],
        release_date="2017-04-14",
        lastfm_tags=["hip-hop", "rap", "west coast", "conscious rap", "street/barrio"],
        mb_area="Los Angeles, US",
        mb_begin_area="Compton, US",
    ),
    Song(
        id="463CkQjx2Zfoiqc9WZVvy3",
        title="Dynamite",
        artist="BTS",
        genre="", mood="",
        energy=0.737, tempo_bpm=114.0, valence=0.743,
        danceability=0.747, acousticness=0.0288,
        instrumentalness=0.0, speechiness=0.073,
        artist_genres=["k-pop", "k-pop boy group", "pop"],
        album_label="BIGHIT MUSIC",
        available_markets=["US", "KR", "JP", "GB", "AU"],
        release_date="2020-08-21",
        lastfm_tags=["k-pop", "kpop", "bts", "3rd-gen kpop", "kpop stan"],
        mb_area="Seoul, KR",
        mb_begin_area="Seoul, KR",
    ),
]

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


# def _fetch_first_n_track_ids(playlist_id: str, n: int) -> list[str]:
#     """Fetch just the first n track IDs from a playlist (one lightweight API call)."""
#     auth = SpotifyClientCredentials(
#         client_id=SPOTIFY_CLIENT_ID,
#         client_secret=SPOTIFY_CLIENT_SECRET,
#     )
#     sp = spotipy.Spotify(auth_manager=auth)
#     page = sp.playlist_tracks(
#         playlist_id,
#         fields="items(track(id))",
#         limit=n,
#         offset=0,
#     )
#     return [
#         item["track"]["id"]
#         for item in page.get("items", [])
#         if item.get("track") and item["track"].get("id")
#     ]
#
#
# # ── Module-scoped fixture: run the pipeline once, share across all tests ──────
#
# @pytest.fixture(scope="module")
# def pipeline():
#     """
#     Run the full pipeline on the first N_TEST_TRACKS from the playlist.
#     Module-scoped so all API calls happen once per test session.
#     """
#     track_ids = _fetch_first_n_track_ids(PLAYLIST_ID, N_TEST_TRACKS)
#     assert track_ids, "No track IDs returned — check playlist ID and Spotify API key."
#
#     raw_tracks = fetch_tracks(track_ids)
#     assert raw_tracks, "fetch_tracks returned no results — check audio features availability."
#
#     songs        = _enrich_batch(raw_tracks)
#     genre_vectors = label_songs(songs)
#     track_vectors = build_vectors(songs, genre_vectors)
#     scored        = score_tracks(_PREF, track_vectors)
#     ranked        = rank_tracks(scored)
#
#     return {
#         "track_ids":    track_ids,
#         "raw_tracks":   raw_tracks,
#         "songs":        songs,
#         "track_vectors": track_vectors,
#         "scored":       scored,
#         "ranked":       ranked,
#     }
#
#
# # ── Stage 1: Spotify ingestion ────────────────────────────────────────────────
#
# class TestSpotifyIngestion:
#     def test_fetches_expected_number_of_tracks(self, pipeline):
#         assert len(pipeline["raw_tracks"]) == N_TEST_TRACKS
#
#     def test_raw_tracks_have_required_fields(self, pipeline):
#         required = {"track_id", "title", "artist", "energy", "valence",
#                     "tempo_bpm", "danceability", "acousticness", "instrumentalness"}
#         for t in pipeline["raw_tracks"]:
#             assert required.issubset(t.keys()), f"Missing fields in track: {t.get('title')}"
#
#     def test_numeric_fields_are_in_range(self, pipeline):
#         for t in pipeline["raw_tracks"]:
#             assert 0.0 <= t["energy"]      <= 1.0
#             assert 0.0 <= t["valence"]     <= 1.0
#             assert 0.0 <= t["danceability"] <= 1.0
#
#
# # ── Stage 1 enrichment: Last.fm + MusicBrainz ─────────────────────────────────
#
# class TestEnrichment:
#     def test_one_song_per_raw_track(self, pipeline):
#         assert len(pipeline["songs"]) == len(pipeline["raw_tracks"])
#
#     def test_songs_have_lastfm_tags_field(self, pipeline):
#         for song in pipeline["songs"]:
#             assert isinstance(song.lastfm_tags, list)
#
#     def test_songs_have_mb_fields(self, pipeline):
#         for song in pipeline["songs"]:
#             assert song.mb_area is None or isinstance(song.mb_area, str)
#             assert song.mb_begin_area is None or isinstance(song.mb_begin_area, str)
#
#
# # ── Stage 2: LLM labeling + vector building ───────────────────────────────────
#
# class TestLabelingAndVectors:
#     def test_one_track_vector_per_song(self, pipeline):
#         assert len(pipeline["track_vectors"]) == len(pipeline["songs"])
#
#     def test_track_vectors_are_correct_type(self, pipeline):
#         for tv in pipeline["track_vectors"]:
#             assert isinstance(tv, TrackVector)
#
#     def test_categorical_fields_are_non_empty_strings(self, pipeline):
#         for tv in pipeline["track_vectors"]:
#             assert isinstance(tv.music_style, str) and tv.music_style
#             assert isinstance(tv.geo_origin,  str) and tv.geo_origin
#             assert isinstance(tv.scene_era,   str) and tv.scene_era
#             assert isinstance(tv.community_context, str) and tv.community_context
#
#     def test_numeric_fields_in_valid_range(self, pipeline):
#         for tv in pipeline["track_vectors"]:
#             assert 0.0 <= tv.energy      <= 1.0
#             assert 0.0 <= tv.valence     <= 1.0
#             assert 0.0 <= tv.tempo_norm  <= 1.0
#             assert 0.0 <= tv.danceability <= 1.0
#             assert 0.0 <= tv.acousticness <= 1.0
#
#
# # ── Stage 3: Scoring + ranking ────────────────────────────────────────────────
#
# class TestScoringAndRanking:
#     def test_one_scored_result_per_track(self, pipeline):
#         assert len(pipeline["scored"]) == len(pipeline["track_vectors"])
#
#     def test_scores_are_floats_in_range(self, pipeline):
#         for _, score, _ in pipeline["scored"]:
#             assert isinstance(score, float)
#             assert 0.0 <= score <= 1.0
#
#     def test_dim_scores_have_all_expected_keys(self, pipeline):
#         expected = {"music_style", "scene_era", "geo_origin", "community_context", "numeric_features"}
#         for _, _, dims in pipeline["scored"]:
#             assert expected.issubset(dims.keys())
#
#     def test_ranked_sorted_descending(self, pipeline):
#         scores = [s for _, s, _ in pipeline["ranked"]]
#         assert scores == sorted(scores, reverse=True)
#
#     def test_print_recommendations_runs_without_error(self, pipeline, capsys):
#         print_recommendations(pipeline["ranked"])
#         out = capsys.readouterr().out
#         assert "Recommendations" in out


# ── Fake-ingestion pipeline: real LLM, no Spotify/Last.fm/MusicBrainz calls ──
#
# Uses hardcoded Song objects with hand-written attributes, tags, and origin
# fields. Exercises label_songs → build_vectors → score_tracks → rank_tracks
# without requiring Spotify, Last.fm, or MusicBrainz API access.

@pytest.fixture(scope="module")
def fake_pipeline():
    """
    Run the labeling + matching stages on hardcoded Song objects.
    Module-scoped so the Gemini LLM calls happen only once.
    """
    genre_vectors = label_songs(_FAKE_SONGS)
    track_vectors = build_vectors(_FAKE_SONGS, genre_vectors)
    scored        = score_tracks(_PREF, track_vectors)
    ranked        = rank_tracks(scored)
    return {
        "songs":         _FAKE_SONGS,
        "genre_vectors": genre_vectors,
        "track_vectors": track_vectors,
        "scored":        scored,
        "ranked":        ranked,
    }


class TestFakeIngestionPipeline:
    def test_one_genre_vector_per_song(self, fake_pipeline):
        assert len(fake_pipeline["genre_vectors"]) == len(_FAKE_SONGS)

    def test_genre_vectors_have_non_empty_labels(self, fake_pipeline):
        for gv in fake_pipeline["genre_vectors"]:
            assert isinstance(gv.music_style, str) and gv.music_style
            assert isinstance(gv.geo_origin,  str) and gv.geo_origin
            assert isinstance(gv.scene_era,   str) and gv.scene_era
            assert isinstance(gv.community_context, str) and gv.community_context

    def test_one_track_vector_per_song(self, fake_pipeline):
        assert len(fake_pipeline["track_vectors"]) == len(_FAKE_SONGS)

    def test_track_vector_numeric_fields_in_range(self, fake_pipeline):
        for tv in fake_pipeline["track_vectors"]:
            assert 0.0 <= tv.energy       <= 1.0
            assert 0.0 <= tv.valence      <= 1.0
            assert 0.0 <= tv.tempo_norm   <= 1.0
            assert 0.0 <= tv.danceability  <= 1.0
            assert 0.0 <= tv.acousticness  <= 1.0

    def test_track_ids_match_song_ids(self, fake_pipeline):
        for tv, song in zip(fake_pipeline["track_vectors"], _FAKE_SONGS):
            assert tv.track_id == str(song.id)

    def test_one_scored_result_per_track(self, fake_pipeline):
        assert len(fake_pipeline["scored"]) == len(_FAKE_SONGS)

    def test_scores_are_floats_in_range(self, fake_pipeline):
        for _, score, _ in fake_pipeline["scored"]:
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0

    def test_ranked_sorted_descending(self, fake_pipeline):
        scores = [s for _, s, _ in fake_pipeline["ranked"]]
        assert scores == sorted(scores, reverse=True)

    def test_bts_scores_higher_than_kendrick_for_kpop_pref(self, fake_pipeline):
        # _PREF is kpop-oriented; BTS should outscore Kendrick Lamar
        scored_by_id = {tv.track_id: score for tv, score, _ in fake_pipeline["scored"]}
        assert scored_by_id["463CkQjx2Zfoiqc9WZVvy3"] > scored_by_id["1xznGGDl5K4JlKHFHCCIgI"]

    def test_print_recommendations_shows_all_three_songs(self, fake_pipeline, capsys):
        print_recommendations(fake_pipeline["ranked"])
        out = capsys.readouterr().out
        assert "Ed Sheeran" in out
        assert "Kendrick Lamar" in out
        assert "BTS" in out
