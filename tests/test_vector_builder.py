"""
Unit tests for labeling/vector_builder.py.
Uses hand-crafted sample songs — no Spotify API calls or real playlist needed.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.models import Song
from labeling.llm_labeler import GenreVector
from labeling.vector_builder import TrackVector, build_vector, build_vectors, save_vectors

# ── Sample data ───────────────────────────────────────────────────────────────

_SONG_KPOP = Song(
    id=1, title="Dynamite", artist="BTS",
    genre="k-pop", mood="happy",
    energy=0.8, tempo_bpm=114.0, valence=0.9,
    danceability=0.75, acousticness=0.05, instrumentalness=0.0,
    speechiness=0.06,
    artist_genres=["k-pop", "pop"],
    release_date="2020-08-21",
    mb_area="Seoul, KR",
)

_SONG_LOFI = Song(
    id=2, title="Rainy Day Study", artist="Chillhop",
    genre="lo-fi", mood="chill",
    energy=0.25, tempo_bpm=75.0, valence=0.4,
    danceability=0.45, acousticness=0.88, instrumentalness=0.92,
    speechiness=0.03,
    artist_genres=["lo-fi"],
    release_date="2021-03-10",
)

_SONG_HIPHOP = Song(
    id=3, title="HUMBLE.", artist="Kendrick Lamar",
    genre="hip-hop", mood="intense",
    energy=0.74, tempo_bpm=150.0, valence=0.43,
    danceability=0.9, acousticness=0.08, instrumentalness=0.0,
    speechiness=0.27,
    artist_genres=["hip hop", "rap"],
    release_date="2017-03-30",
    mb_area="Los Angeles, US",
)

_GV_KPOP = GenreVector(
    geo_origin="Seoul, KR",
    scene_era="3rd-gen kpop",
    community_context="kpop stan",
    music_style="bubble pop",
)

_GV_LOFI = GenreVector(
    geo_origin="uncertain",
    scene_era="bedroom pop",
    community_context="indie blog",
    music_style="lo-fi beat",
)

_GV_HIPHOP = GenreVector(
    geo_origin="Los Angeles, US",
    scene_era="1990s US hip-hop",
    community_context="mainstream radio",
    music_style="trap production",
)

# ── TestBuildVector ───────────────────────────────────────────────────────────

class TestBuildVector:
    def test_categorical_fields_come_from_genre_vector(self):
        tv = build_vector(_SONG_KPOP, _GV_KPOP)
        assert tv.geo_origin        == "Seoul, KR"
        assert tv.scene_era         == "3rd-gen kpop"
        assert tv.community_context == "kpop stan"
        assert tv.music_style       == "bubble pop"

    def test_numeric_fields_come_from_song(self):
        tv = build_vector(_SONG_KPOP, _GV_KPOP)
        assert tv.energy           == 0.8
        assert tv.valence          == 0.9
        assert tv.danceability     == 0.75
        assert tv.acousticness     == 0.05
        assert tv.instrumentalness == 0.0

    def test_tempo_is_normalized(self):
        # 114.0 bpm / TEMPO_NORM_DIVISOR (200) = 0.57
        tv = build_vector(_SONG_KPOP, _GV_KPOP)
        assert tv.tempo_norm == pytest.approx(114.0 / 200)

    def test_track_id_is_string(self):
        # Song.id is an int in the base class; build_vector must stringify it
        tv = build_vector(_SONG_KPOP, _GV_KPOP)
        assert isinstance(tv.track_id, str)
        assert tv.track_id == "1"

    def test_identifier_fields(self):
        tv = build_vector(_SONG_KPOP, _GV_KPOP)
        assert tv.title  == "Dynamite"
        assert tv.artist == "BTS"

    def test_returns_track_vector_instance(self):
        tv = build_vector(_SONG_LOFI, _GV_LOFI)
        assert isinstance(tv, TrackVector)


# ── TestBuildVectors ──────────────────────────────────────────────────────────

class TestBuildVectors:
    def test_returns_correct_length(self):
        songs = [_SONG_KPOP, _SONG_LOFI, _SONG_HIPHOP]
        gvs   = [_GV_KPOP,  _GV_LOFI,   _GV_HIPHOP]
        result = build_vectors(songs, gvs)
        assert len(result) == 3

    def test_songs_and_genre_vectors_paired_in_order(self):
        songs = [_SONG_KPOP, _SONG_LOFI, _SONG_HIPHOP]
        gvs   = [_GV_KPOP,  _GV_LOFI,   _GV_HIPHOP]
        result = build_vectors(songs, gvs)
        assert result[0].music_style == "bubble pop"    # kpop
        assert result[1].music_style == "lo-fi beat"    # lofi
        assert result[2].music_style == "trap production"  # hiphop

    def test_empty_input_returns_empty(self):
        assert build_vectors([], []) == []


# ── TestSaveVectors ───────────────────────────────────────────────────────────

class TestSaveVectors:
    def test_creates_output_file(self, tmp_path):
        tv = build_vector(_SONG_KPOP, _GV_KPOP)
        out = tmp_path / "track_vectors.json"
        with patch("labeling.vector_builder._OUTPUT_FILE", out):
            save_vectors([tv])
        assert out.exists()

    def test_output_is_valid_json_list(self, tmp_path):
        tv = build_vector(_SONG_KPOP, _GV_KPOP)
        out = tmp_path / "track_vectors.json"
        with patch("labeling.vector_builder._OUTPUT_FILE", out):
            save_vectors([tv])
        data = json.loads(out.read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert len(data) == 1

    def test_saved_content_matches_vector(self, tmp_path):
        tv = build_vector(_SONG_HIPHOP, _GV_HIPHOP)
        out = tmp_path / "track_vectors.json"
        with patch("labeling.vector_builder._OUTPUT_FILE", out):
            save_vectors([tv])
        record = json.loads(out.read_text(encoding="utf-8"))[0]
        assert record["track_id"]   == "3"
        assert record["title"]      == "HUMBLE."
        assert record["geo_origin"] == "Los Angeles, US"
        assert record["tempo_norm"] == pytest.approx(150.0 / 200)

    def test_saves_multiple_vectors(self, tmp_path):
        vectors = build_vectors(
            [_SONG_KPOP, _SONG_LOFI, _SONG_HIPHOP],
            [_GV_KPOP,  _GV_LOFI,   _GV_HIPHOP],
        )
        out = tmp_path / "track_vectors.json"
        with patch("labeling.vector_builder._OUTPUT_FILE", out):
            save_vectors(vectors)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert len(data) == 3
