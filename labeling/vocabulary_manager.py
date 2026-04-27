"""
Vocabulary manager for tracking and promoting LLM "other:" labels.

After each pipeline run, scan TrackVectors for labels the LLM could not
fit into the constrained vocabulary (values starting with "other: ").
Log them to an append-only JSONL file, then surface any label that has
appeared for enough distinct songs as a promotion candidate.

Does NOT auto-edit vocabulary.py — the developer reviews vocab_additions.json
and manually adds approved entries.

Entry points:
    append_other_labels(track_vectors) -> None
    check_and_promote_labels()         -> dict[str, list[str]]
"""

import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PROMOTION_THRESHOLD, OTHER_LABELS_FILE, VOCAB_ADDITIONS_FILE

_CATEGORICAL_DIMENSIONS = ("geo_origin", "scene_era", "community_context", "music_style")


def append_other_labels(track_vectors: list) -> None:
    """
    Scan a batch of TrackVectors for "other: ..." labels and append them to
    the other_labels.jsonl log. Accepts TrackVector dataclass instances or
    plain dicts (e.g. after asdict() conversion).

    One JSON line is written per (track, dimension) occurrence:
        {"dimension": "music_style", "value": "cumbia-electronica", "track_id": "..."}

    The file is opened in append mode — existing entries are never modified.

    Parameters
    ----------
    track_vectors : list[TrackVector | dict]
        Output of build_vectors() or a list of asdict()-converted dicts.
    """
    OTHER_LABELS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OTHER_LABELS_FILE, "a", encoding="utf-8") as f:
        for tv in track_vectors:
            record = asdict(tv) if not isinstance(tv, dict) else tv
            track_id = record.get("track_id", "")
            for dim in _CATEGORICAL_DIMENSIONS:
                value = record.get(dim, "")
                if isinstance(value, str) and value.startswith("other: "):
                    label = value[len("other: "):].strip()
                    f.write(json.dumps({
                        "dimension": dim,
                        "value":     label,
                        "track_id":  track_id,
                    }) + "\n")


def check_and_promote_labels() -> dict:
    """
    Read other_labels.jsonl, count unique tracks per (dimension, value),
    and promote any label that reaches PROMOTION_THRESHOLD distinct songs.

    Skips labels already present in vocab_additions.json so re-runs are
    idempotent. Merges new promotions into vocab_additions.json without
    overwriting existing entries.

    Prints a CLI promotion report listing all newly promoted labels.

    Returns
    -------
    dict[str, list[str]]
        Newly promoted labels this run, keyed by dimension.
        Empty dict if nothing was promoted.
    """
    if not OTHER_LABELS_FILE.exists():
        return {}

    # Count unique track_ids per (dimension, value)
    counts: dict = defaultdict(set)  # (dim, value) -> set of track_ids
    with open(OTHER_LABELS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                key = (entry["dimension"], entry["value"])
                counts[key].add(entry["track_id"])
            except (json.JSONDecodeError, KeyError):
                continue

    # Load existing promotion candidates to avoid re-promoting
    existing: dict = {}
    if VOCAB_ADDITIONS_FILE.exists():
        try:
            existing = json.loads(VOCAB_ADDITIONS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            existing = {}

    newly_promoted: dict = defaultdict(list)

    for (dim, value), track_ids in counts.items():
        if len(track_ids) < PROMOTION_THRESHOLD:
            continue
        if value in existing.get(dim, []):
            continue
        newly_promoted[dim].append(value)

    if not newly_promoted:
        return {}

    # Merge into vocab_additions.json (never overwrites existing entries)
    for dim, values in newly_promoted.items():
        existing.setdefault(dim, []).extend(values)

    VOCAB_ADDITIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_ADDITIONS_FILE.write_text(
        json.dumps(existing, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # CLI promotion report
    print(f"\n\U0001f3f7 Vocabulary promotion report:")
    print(f"   The following 'other' labels have reached {PROMOTION_THRESHOLD} songs")
    print(f"   and have been written to {VOCAB_ADDITIONS_FILE}.")
    print(f"   Review and manually add them to labeling/vocabulary.py to activate:\n")
    for dim, values in newly_promoted.items():
        for value in values:
            print(f'   [{dim}]  →  "{value}"')
    print()

    return dict(newly_promoted)
