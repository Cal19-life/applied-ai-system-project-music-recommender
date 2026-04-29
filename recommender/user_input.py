"""
CLI prompt for collecting user music preferences.

Asks the user to pick categorical labels from the constrained vocabulary
and enter numeric feature values (0–1). Returns a UserPreferenceVector.

Entry point:
    get_user_preferences() -> UserPreferenceVector
"""

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from labeling.vocabulary import GEO_ORIGINS, SCENE_ERAS, COMMUNITY_CONTEXTS, MUSIC_STYLES


@dataclass
class UserPreferenceVector:
    """User's stated music preferences, mirroring the TrackVector schema."""
    music_style:       str
    geo_origin:        str
    scene_era:         str
    community_context: str
    energy:            float
    valence:           float
    tempo_min:         float   # normalized 0–1; lower bound of preferred tempo range
    tempo_max:         float   # normalized 0–1; upper bound of preferred tempo range
    danceability:      float
    acousticness:      float


def _prompt_categorical(prompt: str, options: list[str]) -> str:
    """
    Display a numbered vocabulary list and return the user's chosen label.

    Parameters
    ----------
    prompt : str
        Question text shown above the list.
    options : list[str]
        Vocabulary entries to display and validate against.
    """
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  {i:2}. {opt}")
    while True:
        raw = input("Enter number or label: ").strip()
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return options[idx]
        elif raw in options:
            return raw
        print(f"  Invalid choice. Enter a number 1–{len(options)} or an exact label.")


def _prompt_float(prompt: str, lo: float = 0.0, hi: float = 1.0) -> float:
    """
    Prompt for a float in [lo, hi], re-prompting on invalid input.

    Parameters
    ----------
    prompt : str
        Label shown to the user.
    lo, hi : float
        Inclusive bounds for the accepted range.
    """
    while True:
        raw = input(f"{prompt} [{lo}–{hi}]: ").strip()
        try:
            val = float(raw)
            if lo <= val <= hi:
                return val
        except ValueError:
            pass
        print(f"  Enter a number between {lo} and {hi}.")


def get_user_preferences() -> UserPreferenceVector:
    """
    Interactively collect the user's music preferences via CLI.

    Categorical dimensions are chosen from the constrained vocabulary lists.
    Numeric dimensions are entered as floats in 0–1 (tempo is normalized:
    0 ≈ 0 BPM, 1 ≈ 200 BPM, matching TEMPO_NORM_DIVISOR in config.py).
    Tempo is collected as a min/max range; tempo_max is re-prompted if
    it is less than tempo_min.

    Returns
    -------
    UserPreferenceVector
        Fully populated preference vector ready for matching.
    """
    print("\n=== Music Preference Input ===")
    print("Use the vocabulary lists below to describe your taste.\n")

    music_style       = _prompt_categorical("Preferred music style (pick from list):", MUSIC_STYLES)
    geo_origin        = _prompt_categorical("Preferred cultural origin (pick from list):", GEO_ORIGINS)
    scene_era         = _prompt_categorical("Preferred scene/era (pick from list):", SCENE_ERAS)
    community_context = _prompt_categorical("Community context (pick from list):", COMMUNITY_CONTEXTS)

    print("\nNumeric preferences (enter values 0.0–1.0):")
    energy       = _prompt_float("  Energy")
    valence      = _prompt_float("  Valence (mood positivity)")
    tempo_min    = _prompt_float("  Tempo range — min (0 = ~0 BPM, 1 = ~200 BPM)")
    tempo_max    = _prompt_float("  Tempo range — max (must be ≥ min)")
    while tempo_max < tempo_min:
        print(f"  Tempo max must be ≥ tempo min ({tempo_min}).")
        tempo_max = _prompt_float("  Tempo range — max")
    danceability = _prompt_float("  Danceability")
    acousticness = _prompt_float("  Acousticness")

    return UserPreferenceVector(
        music_style=music_style,
        geo_origin=geo_origin,
        scene_era=scene_era,
        community_context=community_context,
        energy=energy,
        valence=valence,
        tempo_min=tempo_min,
        tempo_max=tempo_max,
        danceability=danceability,
        acousticness=acousticness,
    )
