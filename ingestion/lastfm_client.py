"""
Last.fm tag fetcher for retrieving user-generated tags per track.

Tags are the primary signal for scene_era and community_context dimensions.
They capture both online scenes (TikTok viral, anime/gaming) and offline
cultural contexts (New Orleans brass, Lagos street, Bronx hip-hop).

Entry point:
    fetch_tags(artist_name, track_name) -> list[str]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import LASTFM_API_KEY

import requests

_BASE_URL         = "http://ws.audioscrobbler.com/2.0/"
_TOP_N            = 5    # number of tags to return per track
_REQUEST_TIMEOUT  = 10   # seconds before giving up on a Last.fm request


def fetch_tags(artist_name: str, track_name: str) -> list[str]:
    """
    Fetch the top user-generated tags for a track from the Last.fm API.

    Tags are returned lowercase and limited to the top _TOP_N by Last.fm's
    own popularity ranking. On any lookup failure (network error, track not
    found, malformed response), returns an empty list rather than raising —
    the pipeline treats missing tags as an empty signal, not a fatal error.

    Parameters
    ----------
    artist_name : str
        Artist name (as returned by Spotify).
    track_name : str
        Track name (as returned by Spotify).

    Returns
    -------
    list[str]
        Up to 5 lowercase tag strings, e.g. ["k-pop", "dance pop", "kpop"].
        Empty list on lookup failure or when the track has no tags.
    """
    params = {
        "method":  "track.gettoptags",
        "artist":  artist_name,
        "track":   track_name,
        "api_key": LASTFM_API_KEY,
        "format":  "json",
    }
    try:
        response = requests.get(_BASE_URL, params=params, timeout=_REQUEST_TIMEOUT)
        response.raise_for_status()
        data = response.json()

        # Last.fm returns {"toptags": {"tag": [{"name": ..., "count": ...}, ...]}}
        # When the track is not found, it returns an "error" key instead.
        if "error" in data:
            return []

        tags = data.get("toptags", {}).get("tag", [])
        return [t["name"].lower() for t in tags[:_TOP_N]]

    except (requests.RequestException, KeyError, ValueError) as e:
        print(f"[lastfm] Warning: could not fetch tags for '{artist_name} - {track_name}': {e}")
        return []
