"""
Unit tests for the recommender package (user_input.py, matcher.py, output.py).

Uses hardcoded sample data. No real API calls are made —
Gemini calls inside matcher._score_categorical are patched out.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labeling.vector_builder import TrackVector
from labeling.vocabulary import MUSIC_STYLES, GEO_ORIGINS, SCENE_ERAS, COMMUNITY_CONTEXTS
from recommender.user_input import (
    UserPreferenceVector,
    _prompt_categorical,
    _prompt_float,
    get_user_preferences,
)
from recommender.matcher import _score_numeric, score_track, score_tracks
from recommender.output import rank_tracks, print_recommendations


# ── Sample data ───────────────────────────────────────────────────────────────

_USER_PREF = UserPreferenceVector(
    music_style="bubble pop",
    geo_origin="Seoul, KR",
    scene_era="3rd-gen kpop",
    community_context="kpop stan",
    energy=0.8,
    valence=0.9,
    tempo_min=0.4,
    tempo_max=0.6,
    danceability=0.8,
    acousticness=0.1,
)

_TRACK_CLOSE = TrackVector(
    track_id="t1", title="Dynamite", artist="BTS",
    geo_origin="Seoul, KR", scene_era="3rd-gen kpop",
    community_context="kpop stan", music_style="bubble pop",
    energy=0.8, valence=0.9, danceability=0.8,
    acousticness=0.1, instrumentalness=0.0, tempo_norm=0.5,  # within [0.4, 0.6]
)

_TRACK_PARTIAL = TrackVector(
    track_id="t2", title="HUMBLE.", artist="Kendrick Lamar",
    geo_origin="Los Angeles, US", scene_era="1990s US hip-hop",
    community_context="street/barrio", music_style="trap production",
    energy=0.6, valence=0.4, danceability=0.7,
    acousticness=0.05, instrumentalness=0.0, tempo_norm=0.65,
)

_TRACK_FAR = TrackVector(
    track_id="t3", title="Lo-fi Study", artist="Chillhop",
    geo_origin="London, UK", scene_era="bedroom pop",
    community_context="indie blog", music_style="lo-fi beat",
    energy=0.3, valence=0.5, danceability=0.5,
    acousticness=0.7, instrumentalness=0.8, tempo_norm=0.35,
)

_ALL_TRACKS = [_TRACK_CLOSE, _TRACK_PARTIAL, _TRACK_FAR]

_DUMMY_DIMS = {
    "music_style": 0.5, "scene_era": 0.5,
    "geo_origin": 0.5, "community_context": 0.5,
    "numeric_features": 0.5,
}


# ── TestPromptCategorical ─────────────────────────────────────────────────────

class TestPromptCategorical:
    def test_valid_number_returns_label(self):
        with patch("builtins.input", return_value="1"):
            result = _prompt_categorical("Pick:", MUSIC_STYLES)
        assert result == MUSIC_STYLES[0]

    def test_valid_string_returns_label(self):
        target = MUSIC_STYLES[2]
        with patch("builtins.input", return_value=target):
            result = _prompt_categorical("Pick:", MUSIC_STYLES)
        assert result == target

    def test_last_item_selectable_by_number(self):
        with patch("builtins.input", return_value=str(len(MUSIC_STYLES))):
            result = _prompt_categorical("Pick:", MUSIC_STYLES)
        assert result == MUSIC_STYLES[-1]

    def test_invalid_then_valid_reprompts(self):
        with patch("builtins.input", side_effect=["999", "not-a-style", "1"]):
            result = _prompt_categorical("Pick:", MUSIC_STYLES)
        assert result == MUSIC_STYLES[0]

    def test_zero_is_invalid(self):
        with patch("builtins.input", side_effect=["0", "1"]):
            result = _prompt_categorical("Pick:", MUSIC_STYLES)
        assert result == MUSIC_STYLES[0]


# ── TestPromptFloat ───────────────────────────────────────────────────────────

class TestPromptFloat:
    def test_valid_float_returned(self):
        with patch("builtins.input", return_value="0.7"):
            result = _prompt_float("Energy")
        assert result == pytest.approx(0.7)

    def test_lower_boundary_accepted(self):
        with patch("builtins.input", return_value="0.0"):
            result = _prompt_float("X")
        assert result == pytest.approx(0.0)

    def test_upper_boundary_accepted(self):
        with patch("builtins.input", return_value="1.0"):
            result = _prompt_float("X")
        assert result == pytest.approx(1.0)

    def test_above_range_then_valid_reprompts(self):
        with patch("builtins.input", side_effect=["1.5", "0.5"]):
            result = _prompt_float("X")
        assert result == pytest.approx(0.5)

    def test_below_range_then_valid_reprompts(self):
        with patch("builtins.input", side_effect=["-0.1", "0.3"]):
            result = _prompt_float("X")
        assert result == pytest.approx(0.3)

    def test_non_numeric_then_valid_reprompts(self):
        with patch("builtins.input", side_effect=["abc", "0.3"]):
            result = _prompt_float("X")
        assert result == pytest.approx(0.3)


# ── TestGetUserPreferences ────────────────────────────────────────────────────

class TestGetUserPreferences:
    _BASE_INPUTS = [
        "1",    # music_style  (by number)
        "1",    # geo_origin
        "1",    # scene_era
        "1",    # community_context
        "0.8",  # energy
        "0.9",  # valence
        "0.4",  # tempo_min
        "0.6",  # tempo_max
        "0.8",  # danceability
        "0.1",  # acousticness
    ]

    def test_returns_user_preference_vector(self):
        with patch("builtins.input", side_effect=self._BASE_INPUTS):
            result = get_user_preferences()
        assert isinstance(result, UserPreferenceVector)

    def test_fields_populated_from_inputs(self):
        with patch("builtins.input", side_effect=self._BASE_INPUTS):
            result = get_user_preferences()
        assert result.music_style == MUSIC_STYLES[0]
        assert result.geo_origin  == GEO_ORIGINS[0]
        assert result.energy      == pytest.approx(0.8)
        assert result.tempo_min   == pytest.approx(0.4)
        assert result.tempo_max   == pytest.approx(0.6)

    def test_tempo_max_less_than_min_reprompts(self):
        inputs = [
            "1", "1", "1", "1",   # categorical dims
            "0.8", "0.9",          # energy, valence
            "0.6",                 # tempo_min
            "0.3",                 # tempo_max — invalid (below min)
            "0.8",                 # tempo_max — valid retry
            "0.8", "0.1",          # danceability, acousticness
        ]
        with patch("builtins.input", side_effect=inputs):
            result = get_user_preferences()
        assert result.tempo_max >= result.tempo_min

    def test_tempo_max_equal_to_min_accepted(self):
        inputs = list(self._BASE_INPUTS)
        inputs[6] = "0.5"   # tempo_min
        inputs[7] = "0.5"   # tempo_max == tempo_min → valid
        with patch("builtins.input", side_effect=inputs):
            result = get_user_preferences()
        assert result.tempo_min == pytest.approx(result.tempo_max)


# ── TestScoreNumeric ──────────────────────────────────────────────────────────

class TestScoreNumeric:
    def test_perfect_numeric_match_scores_one(self):
        pref = UserPreferenceVector(
            music_style="bubble pop", geo_origin="Seoul, KR",
            scene_era="3rd-gen kpop", community_context="kpop stan",
            energy=0.8, valence=0.9, tempo_min=0.5, tempo_max=0.5,
            danceability=0.8, acousticness=0.1,
        )
        track = TrackVector(
            track_id="t", title="T", artist="A",
            geo_origin="Seoul, KR", scene_era="3rd-gen kpop",
            community_context="kpop stan", music_style="bubble pop",
            energy=0.8, valence=0.9, danceability=0.8,
            acousticness=0.1, instrumentalness=0.0, tempo_norm=0.5,
        )
        assert _score_numeric(pref, track) == pytest.approx(1.0)

    def test_tempo_in_range_gives_full_tempo_credit(self):
        # _TRACK_CLOSE: tempo_norm=0.5, _USER_PREF: [0.4, 0.6] — all features match
        score = _score_numeric(_USER_PREF, _TRACK_CLOSE)
        assert score == pytest.approx(1.0)

    def test_tempo_below_range_reduces_score(self):
        track = TrackVector(
            track_id="t", title="T", artist="A",
            geo_origin="Seoul, KR", scene_era="3rd-gen kpop",
            community_context="kpop stan", music_style="bubble pop",
            energy=0.8, valence=0.9, danceability=0.8,
            acousticness=0.1, instrumentalness=0.0,
            tempo_norm=0.2,  # below tempo_min=0.4; penalty = 0.4-0.2 = 0.2
        )
        score = _score_numeric(_USER_PREF, track)
        # tempo_sim = 1 - 0.2 = 0.8; all others = 1.0; avg = (4*1.0 + 0.8)/5
        assert score == pytest.approx(0.96)

    def test_tempo_above_range_reduces_score(self):
        track = TrackVector(
            track_id="t", title="T", artist="A",
            geo_origin="Seoul, KR", scene_era="3rd-gen kpop",
            community_context="kpop stan", music_style="bubble pop",
            energy=0.8, valence=0.9, danceability=0.8,
            acousticness=0.1, instrumentalness=0.0,
            tempo_norm=0.9,  # above tempo_max=0.6; penalty = 0.9-0.6 = 0.3
        )
        score = _score_numeric(_USER_PREF, track)
        # tempo_sim = 1 - 0.3 = 0.7; avg = (4*1.0 + 0.7)/5
        assert score == pytest.approx(0.94)

    def test_mismatched_features_lower_score(self):
        score = _score_numeric(_USER_PREF, _TRACK_FAR)
        assert score < 0.8


# ── TestScoreTrack ────────────────────────────────────────────────────────────

class TestScoreTrack:
    _ALL_ONE  = {"music_style": 1.0, "scene_era": 1.0, "geo_origin": 1.0, "community_context": 1.0}
    _ALL_HALF = {"music_style": 0.5, "scene_era": 0.5, "geo_origin": 0.5, "community_context": 0.5}

    def test_returns_float_and_dim_scores_dict(self):
        with patch("recommender.matcher._score_categorical", return_value=self._ALL_ONE):
            final, dims = score_track(_USER_PREF, _TRACK_CLOSE)
        assert isinstance(final, float)
        assert isinstance(dims, dict)

    def test_dim_scores_has_all_five_keys(self):
        with patch("recommender.matcher._score_categorical", return_value=self._ALL_ONE):
            _, dims = score_track(_USER_PREF, _TRACK_CLOSE)
        assert set(dims.keys()) == {
            "music_style", "scene_era", "geo_origin",
            "community_context", "numeric_features",
        }

    def test_all_perfect_scores_near_one(self):
        with patch("recommender.matcher._score_categorical", return_value=self._ALL_ONE):
            final, _ = score_track(_USER_PREF, _TRACK_CLOSE)
        assert final > 0.9

    def test_all_half_scores_exactly_half(self):
        # categorical all 0.5, numeric mocked to 0.5 → weighted avg = 0.5
        with patch("recommender.matcher._score_categorical", return_value=self._ALL_HALF):
            with patch("recommender.matcher._score_numeric", return_value=0.5):
                final, _ = score_track(_USER_PREF, _TRACK_CLOSE)
        assert final == pytest.approx(0.5, abs=1e-4)


# ── TestScoreTracks ───────────────────────────────────────────────────────────

class TestScoreTracks:
    _MOCK_CAT = {"music_style": 0.8, "scene_era": 0.8, "geo_origin": 0.8, "community_context": 0.8}

    def test_returns_one_result_per_track(self):
        with patch("recommender.matcher._score_categorical", return_value=self._MOCK_CAT):
            results = score_tracks(_USER_PREF, _ALL_TRACKS)
        assert len(results) == len(_ALL_TRACKS)

    def test_result_tuple_has_correct_types(self):
        with patch("recommender.matcher._score_categorical", return_value=self._MOCK_CAT):
            results = score_tracks(_USER_PREF, [_TRACK_CLOSE])
        track, score, dims = results[0]
        assert isinstance(track, TrackVector)
        assert isinstance(score, float)
        assert isinstance(dims, dict)

    def test_empty_track_list_returns_empty(self):
        with patch("recommender.matcher._score_categorical", return_value=self._MOCK_CAT):
            results = score_tracks(_USER_PREF, [])
        assert results == []


# ── TestRankTracks ────────────────────────────────────────────────────────────

class TestRankTracks:
    def _scored(self, scores):
        tracks = [_TRACK_CLOSE, _TRACK_PARTIAL, _TRACK_FAR]
        return [(t, s, _DUMMY_DIMS) for t, s in zip(tracks, scores)]

    def test_sorted_descending(self):
        ranked = rank_tracks(self._scored([0.5, 0.9, 0.3]))
        scores = [s for _, s, _ in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_top_n_slice(self):
        ranked = rank_tracks(self._scored([0.5, 0.9, 0.3]), n=2)
        assert len(ranked) == 2

    def test_top_n_returns_highest(self):
        ranked = rank_tracks(self._scored([0.5, 0.9, 0.3]), n=1)
        assert ranked[0][1] == 0.9

    def test_n_larger_than_list_returns_all(self):
        ranked = rank_tracks(self._scored([0.5, 0.9]), n=50)
        assert len(ranked) == 2

    def test_empty_input_returns_empty(self):
        assert rank_tracks([]) == []


# ── TestPrintRecommendations ──────────────────────────────────────────────────

class TestPrintRecommendations:
    def _ranked(self, cat_score: float):
        dims = {
            "music_style": cat_score, "scene_era": cat_score,
            "geo_origin": cat_score, "community_context": cat_score,
            "numeric_features": 0.8,
        }
        return [(_TRACK_CLOSE, 0.85, dims)]

    def test_prints_artist_and_title(self, capsys):
        print_recommendations(self._ranked(0.5))
        out = capsys.readouterr().out
        assert "BTS" in out
        assert "Dynamite" in out

    def test_prints_score_rounded_to_two_decimals(self, capsys):
        print_recommendations(self._ranked(0.5))
        out = capsys.readouterr().out
        assert "0.85" in out

    def test_check_marks_shown_above_threshold(self, capsys):
        print_recommendations(self._ranked(0.8))  # all dims > 0.7
        out = capsys.readouterr().out
        assert "✓" in out

    def test_no_check_marks_below_threshold(self, capsys):
        print_recommendations(self._ranked(0.5))  # all dims < 0.7
        out = capsys.readouterr().out
        assert "✓" not in out

    def test_rank_numbers_printed(self, capsys):
        ranked = [
            (_TRACK_CLOSE,   0.9, _DUMMY_DIMS),
            (_TRACK_PARTIAL, 0.7, _DUMMY_DIMS),
        ]
        print_recommendations(ranked)
        out = capsys.readouterr().out
        assert " 1." in out
        assert " 2." in out

    def test_empty_list_prints_zero_header(self, capsys):
        print_recommendations([])
        out = capsys.readouterr().out
        assert "Top 0 Recommendations" in out
