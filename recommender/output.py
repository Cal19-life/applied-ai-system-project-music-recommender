"""
Recommendation ranking and output formatter.

rank_tracks() is called inside the expansion loop by main.py to get the
current top-N for threshold checking. print_recommendations() is called
once after the loop exits to display the final results.

Entry points:
    rank_tracks(scored_tracks, n)      -> list[tuple[TrackVector, float, dict]]
    print_recommendations(ranked_tracks) -> None
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import N_RESULTS
from labeling.vector_builder import TrackVector

_MATCH_THRESHOLD  = 0.7
_CATEGORICAL_DIMS = ("music_style", "scene_era", "geo_origin", "community_context")


def rank_tracks(
    scored_tracks: list[tuple[TrackVector, float, dict[str, float]]],
    n: int = N_RESULTS,
) -> list[tuple[TrackVector, float, dict[str, float]]]:
    """
    Sort scored tracks by final score descending and return the top N.

    Called by main.py after each batch to compute the median threshold check.

    Parameters
    ----------
    scored_tracks : list[tuple[TrackVector, float, dict[str, float]]]
        Full pool of scored tracks accumulated across all batches so far.
    n : int
        Number of top results to return. Defaults to N_RESULTS from config.py.

    Returns
    -------
    list[tuple[TrackVector, float, dict[str, float]]]
        Top-N entries sorted by score descending.
    """
    return sorted(scored_tracks, key=lambda x: x[1], reverse=True)[:n]


def print_recommendations(
    ranked_tracks: list[tuple[TrackVector, float, dict[str, float]]],
) -> None:
    """
    Print the final ranked recommendation list to the CLI.

    Called once by main.py after the expansion loop exits.
    Expects a pre-ranked, pre-sliced list (output of rank_tracks()).

    Output format per track:
        <rank>. <artist> — <title>    [score: X.XX]    ✓ <dim>  ✓ <dim>

    Categorical dimensions with score > 0.7 are flagged with ✓.
    numeric_features is not flagged — it is an aggregate with no single label.

    Parameters
    ----------
    ranked_tracks : list[tuple[TrackVector, float, dict[str, float]]]
        Pre-sorted, pre-sliced list from rank_tracks().
    """
    print(f"\n=== Top {len(ranked_tracks)} Recommendations ===\n")

    for rank, (track, final_score, dim_scores) in enumerate(ranked_tracks, 1):
        matched_dims = [
            dim for dim in _CATEGORICAL_DIMS
            if dim_scores.get(dim, 0.0) > _MATCH_THRESHOLD
        ]
        match_flags = "   ".join(f"✓ {dim}" for dim in matched_dims)

        print(
            f"  {rank:2}. {track.artist} — {track.title}"
            f"    [score: {final_score:.2f}]"
            + (f"    {match_flags}" if match_flags else "")
        )

    print()
