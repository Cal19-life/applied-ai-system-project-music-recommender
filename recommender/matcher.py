"""
Semantic matcher for scoring TrackVectors against a UserPreferenceVector.

Categorical dimensions (music_style, scene_era, geo_origin, community_context)
are scored via a single Gemini Flash call that returns 0.0–1.0 similarity
per dimension for a given track. Numeric dimensions are scored as
1 – normalized distance. Final score is a weighted average using WEIGHTS
from config.py.

Entry points:
    score_track(user_pref, track)   -> tuple[float, dict[str, float]]
    score_tracks(user_pref, tracks) -> list[tuple[TrackVector, float, dict[str, float]]]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import WEIGHTS, GOOGLE_API_KEY
from labeling.vector_builder import TrackVector
from recommender.user_input import UserPreferenceVector

from google import genai

_GEMINI_MODEL = "gemini-2.0-flash"
_gemini_client = genai.Client(api_key=GOOGLE_API_KEY)

_CATEGORICAL_DIMS = ("music_style", "scene_era", "geo_origin", "community_context")

_SIMILARITY_PROMPT = """\
You are a music similarity scorer. Given a user's preference label and a track's
label for each of 4 dimensions, return a JSON object with a semantic similarity
score (0.0 to 1.0) per dimension.
1.0 = identical or essentially the same; 0.0 = completely unrelated.
Consider cultural and stylistic proximity, not just string matching.
Example: "soft rock ballad" vs "live-band rock" → 0.7
Respond in JSON only, no preamble.

User preference vs track label:
- music_style:       "{user_music_style}" vs "{track_music_style}"
- scene_era:         "{user_scene_era}" vs "{track_scene_era}"
- geo_origin:        "{user_geo_origin}" vs "{track_geo_origin}"
- community_context: "{user_community_context}" vs "{track_community_context}"

Return exactly:
{{"music_style": <float>, "scene_era": <float>, "geo_origin": <float>, "community_context": <float>}}
"""


def _score_categorical(user_pref: UserPreferenceVector, track: TrackVector) -> dict[str, float]:
    """
    Score semantic similarity for all 4 categorical dims in one Gemini Flash call.

    Falls back to 0.5 (neutral) for any dimension that cannot be parsed,
    so a single API failure does not crash the entire matching run.

    Parameters
    ----------
    user_pref : UserPreferenceVector
    track : TrackVector

    Returns
    -------
    dict[str, float]
        Keys: music_style, scene_era, geo_origin, community_context.
    """
    prompt = _SIMILARITY_PROMPT.format(
        user_music_style=user_pref.music_style,
        track_music_style=track.music_style,
        user_scene_era=user_pref.scene_era,
        track_scene_era=track.scene_era,
        user_geo_origin=user_pref.geo_origin,
        track_geo_origin=track.geo_origin,
        user_community_context=user_pref.community_context,
        track_community_context=track.community_context,
    )
    try:
        response = _gemini_client.models.generate_content(model=_GEMINI_MODEL, contents=prompt)
        text = response.text.strip()
        if text.startswith("```"):
            text = "\n".join(text.splitlines()[1:-1])
        scores = json.loads(text)
        return {dim: float(scores.get(dim, 0.5)) for dim in _CATEGORICAL_DIMS}
    except Exception:
        return {dim: 0.5 for dim in _CATEGORICAL_DIMS}


def _score_numeric(user_pref: UserPreferenceVector, track: TrackVector) -> float:
    """
    Compute average numeric similarity across user-specified feature dimensions.

    Point features (energy, valence, danceability, acousticness):
        similarity = 1 – |user_value – track_value|

    Tempo (range preference):
        1.0 if track.tempo_norm falls within [tempo_min, tempo_max];
        otherwise penalized by distance to the nearest bound (clamped to 0).

    instrumentalness is excluded — the user provides no preference for it.

    Parameters
    ----------
    user_pref : UserPreferenceVector
    track : TrackVector

    Returns
    -------
    float
        Average similarity across all 5 numeric dimensions (0–1).
    """
    point_features = {
        "energy":       (user_pref.energy,      track.energy),
        "valence":      (user_pref.valence,      track.valence),
        "danceability": (user_pref.danceability, track.danceability),
        "acousticness": (user_pref.acousticness, track.acousticness),
    }
    scores = [1.0 - abs(u - t) for u, t in point_features.values()]

    # Tempo range: full score if within range, penalized by overshoot otherwise
    if user_pref.tempo_min <= track.tempo_norm <= user_pref.tempo_max:
        tempo_sim = 1.0
    elif track.tempo_norm < user_pref.tempo_min:
        tempo_sim = max(0.0, 1.0 - (user_pref.tempo_min - track.tempo_norm))
    else:
        tempo_sim = max(0.0, 1.0 - (track.tempo_norm - user_pref.tempo_max))
    scores.append(tempo_sim)

    return sum(scores) / len(scores)


def score_track(
    user_pref: UserPreferenceVector,
    track: TrackVector,
) -> tuple[float, dict[str, float]]:
    """
    Compute the weighted final match score for a single track.

    Parameters
    ----------
    user_pref : UserPreferenceVector
    track : TrackVector

    Returns
    -------
    tuple[float, dict[str, float]]
        (final_score, per_dimension_scores)
        per_dimension_scores keys: music_style, scene_era, geo_origin,
        community_context, numeric_features.
        Caller can use per_dimension_scores to flag dims with score > 0.7.
    """
    cat_scores = _score_categorical(user_pref, track)
    num_score  = _score_numeric(user_pref, track)

    dim_scores = {**cat_scores, "numeric_features": num_score}
    final = sum(WEIGHTS[dim] * dim_scores[dim] for dim in WEIGHTS)

    return round(final, 4), dim_scores


def score_tracks(
    user_pref: UserPreferenceVector,
    tracks: list[TrackVector],
) -> list[tuple[TrackVector, float, dict[str, float]]]:
    """
    Score all tracks against the user's preference vector.

    Parameters
    ----------
    user_pref : UserPreferenceVector
    tracks : list[TrackVector]

    Returns
    -------
    list[tuple[TrackVector, float, dict[str, float]]]
        Each element: (track, final_score, per_dimension_scores).
        List is unsorted — call output.print_recommendations() to rank and display.
    """
    results = []
    for track in tracks:
        final, dim_scores = score_track(user_pref, track)
        results.append((track, final, dim_scores))
    return results
