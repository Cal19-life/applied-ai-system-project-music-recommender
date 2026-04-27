"""
Unit tests for labeling/vocabulary_manager.py.
File paths are redirected to tmp_path — nothing touches data/ during tests.
PROMOTION_THRESHOLD is patched to 2 to avoid writing 20 dummy JSONL entries.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labeling.vocabulary_manager import append_other_labels, check_and_promote_labels

# ── Sample track vector dicts ─────────────────────────────────────────────────

_TV_OTHER_TWO_DIMS = {
    "track_id":        "t1",
    "title":           "Test Song",
    "artist":          "Test Artist",
    "geo_origin":      "other: nairobi-ke",       # should be logged
    "scene_era":       "3rd-gen kpop",            # should be skipped
    "community_context": "kpop stan",             # should be skipped
    "music_style":     "other: cumbia-electronica",  # should be logged
    "energy": 0.8, "valence": 0.7, "danceability": 0.65,
    "acousticness": 0.1, "instrumentalness": 0.0, "tempo_norm": 0.57,
}

_TV_NO_OTHER = {
    "track_id":        "t2",
    "title":           "Normal Song",
    "artist":          "Normal Artist",
    "geo_origin":      "Seoul, KR",
    "scene_era":       "3rd-gen kpop",
    "community_context": "kpop stan",
    "music_style":     "bubble pop",
    "energy": 0.9, "valence": 0.9, "danceability": 0.8,
    "acousticness": 0.05, "instrumentalness": 0.0, "tempo_norm": 0.57,
}

_TV_OTHER_STYLE = {
    "track_id":        "t3",
    "title":           "Another Song",
    "artist":          "Another Artist",
    "geo_origin":      "Lagos, NG",
    "scene_era":       "Afrobeats 2010s",
    "community_context": "street/barrio",
    "music_style":     "other: cumbia-electronica",  # same label as t1
    "energy": 0.7, "valence": 0.6, "danceability": 0.7,
    "acousticness": 0.2, "instrumentalness": 0.0, "tempo_norm": 0.6,
}


# ── TestAppendOtherLabels ─────────────────────────────────────────────────────

class TestAppendOtherLabels:
    def test_creates_file_and_logs_other_labels(self, tmp_path):
        out = tmp_path / "other_labels.jsonl"
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", out):
            append_other_labels([_TV_OTHER_TWO_DIMS])

        assert out.exists()
        lines = [json.loads(l) for l in out.read_text().strip().splitlines()]
        assert len(lines) == 2  # geo_origin + music_style

    def test_logged_entry_has_correct_fields(self, tmp_path):
        out = tmp_path / "other_labels.jsonl"
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", out):
            append_other_labels([_TV_OTHER_TWO_DIMS])

        lines = [json.loads(l) for l in out.read_text().strip().splitlines()]
        geo_entry = next(l for l in lines if l["dimension"] == "geo_origin")
        assert geo_entry["value"]    == "nairobi-ke"       # "other: " prefix stripped
        assert geo_entry["track_id"] == "t1"

    def test_skips_non_other_labels(self, tmp_path):
        out = tmp_path / "other_labels.jsonl"
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", out):
            append_other_labels([_TV_NO_OTHER])

        # File may not exist at all, or be empty
        assert not out.exists() or out.read_text().strip() == ""

    def test_appends_without_overwriting(self, tmp_path):
        out = tmp_path / "other_labels.jsonl"
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", out):
            append_other_labels([_TV_OTHER_TWO_DIMS])
            append_other_labels([_TV_OTHER_STYLE])

        lines = out.read_text().strip().splitlines()
        assert len(lines) == 3  # 2 from first call + 1 from second

    def test_accepts_dataclass_instances(self, tmp_path):
        from labeling.vector_builder import TrackVector
        tv = TrackVector(
            track_id="t99", title="DC Track", artist="DC Artist",
            geo_origin="other: accra-gh",
            scene_era="Afrobeats 2010s",
            community_context="street/barrio",
            music_style="afropop",
            energy=0.7, valence=0.6, danceability=0.65,
            acousticness=0.1, instrumentalness=0.0, tempo_norm=0.55,
        )
        out = tmp_path / "other_labels.jsonl"
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", out):
            append_other_labels([tv])

        lines = [json.loads(l) for l in out.read_text().strip().splitlines()]
        assert len(lines) == 1
        assert lines[0]["value"] == "accra-gh"


# ── TestCheckAndPromoteLabels ─────────────────────────────────────────────────

class TestCheckAndPromoteLabels:
    def _write_jsonl(self, path: Path, entries: list) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry) + "\n")

    def test_returns_empty_when_no_jsonl_file(self, tmp_path):
        missing = tmp_path / "other_labels.jsonl"
        additions = tmp_path / "vocab_additions.json"
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", missing), \
             patch("labeling.vocabulary_manager.VOCAB_ADDITIONS_FILE", additions):
            result = check_and_promote_labels()
        assert result == {}

    def test_returns_empty_when_below_threshold(self, tmp_path):
        jsonl = tmp_path / "other_labels.jsonl"
        additions = tmp_path / "vocab_additions.json"
        # Only 1 unique track_id — below threshold of 2
        self._write_jsonl(jsonl, [
            {"dimension": "music_style", "value": "cumbia-electronica", "track_id": "t1"},
        ])
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", jsonl), \
             patch("labeling.vocabulary_manager.VOCAB_ADDITIONS_FILE", additions), \
             patch("labeling.vocabulary_manager.PROMOTION_THRESHOLD", 2):
            result = check_and_promote_labels()
        assert result == {}

    def test_promotes_label_at_threshold(self, tmp_path):
        jsonl = tmp_path / "other_labels.jsonl"
        additions = tmp_path / "vocab_additions.json"
        # 2 unique track_ids — meets threshold of 2
        self._write_jsonl(jsonl, [
            {"dimension": "music_style", "value": "cumbia-electronica", "track_id": "t1"},
            {"dimension": "music_style", "value": "cumbia-electronica", "track_id": "t2"},
        ])
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", jsonl), \
             patch("labeling.vocabulary_manager.VOCAB_ADDITIONS_FILE", additions), \
             patch("labeling.vocabulary_manager.PROMOTION_THRESHOLD", 2):
            result = check_and_promote_labels()

        assert "music_style" in result
        assert "cumbia-electronica" in result["music_style"]
        saved = json.loads(additions.read_text())
        assert "cumbia-electronica" in saved["music_style"]

    def test_deduplicates_same_track(self, tmp_path):
        jsonl = tmp_path / "other_labels.jsonl"
        additions = tmp_path / "vocab_additions.json"
        # Same track_id appears twice — should still count as 1
        self._write_jsonl(jsonl, [
            {"dimension": "music_style", "value": "cumbia-electronica", "track_id": "t1"},
            {"dimension": "music_style", "value": "cumbia-electronica", "track_id": "t1"},
        ])
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", jsonl), \
             patch("labeling.vocabulary_manager.VOCAB_ADDITIONS_FILE", additions), \
             patch("labeling.vocabulary_manager.PROMOTION_THRESHOLD", 2):
            result = check_and_promote_labels()
        assert result == {}  # only 1 unique track, below threshold of 2

    def test_skips_already_promoted_labels(self, tmp_path):
        jsonl = tmp_path / "other_labels.jsonl"
        additions = tmp_path / "vocab_additions.json"
        # Label already in vocab_additions.json
        additions.write_text(json.dumps({"music_style": ["cumbia-electronica"]}))
        self._write_jsonl(jsonl, [
            {"dimension": "music_style", "value": "cumbia-electronica", "track_id": "t1"},
            {"dimension": "music_style", "value": "cumbia-electronica", "track_id": "t2"},
        ])
        with patch("labeling.vocabulary_manager.OTHER_LABELS_FILE", jsonl), \
             patch("labeling.vocabulary_manager.VOCAB_ADDITIONS_FILE", additions), \
             patch("labeling.vocabulary_manager.PROMOTION_THRESHOLD", 2):
            result = check_and_promote_labels()
        assert result == {}  # already promoted, should not appear again
