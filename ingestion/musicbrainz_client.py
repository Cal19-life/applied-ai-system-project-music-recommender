"""
MusicBrainz client for fetching artist geographic origin data.

Used exclusively for the geo_origin dimension — MusicBrainz area data is
editorially maintained and more reliable than Last.fm for city/country of
cultural origin. Does NOT inform music_style (geographic association is too
indirect a sonic signal).

The returned values are passed to the LLM as a structured prior so it refines
a known value for geo_origin rather than guessing from scratch.

Entry point:
    fetch_artist_origin(artist_name) -> dict
"""

import musicbrainzngs

# MusicBrainz requires a descriptive User-Agent before any API call.
# Rate limit: 1 req/sec — musicbrainzngs enforces this automatically.
musicbrainzngs.set_useragent(
    "MusicRecommender",
    "0.1",
    "music-recommender-prototype",
)

_EMPTY = {"area": None, "begin_area": None}


def _format_area(area: dict) -> str | None:
    """
    Format a MusicBrainz area dict into a human-readable string.

    Attempts 'City, CC' format using ISO codes when available.
    Country-level areas carry iso-3166-1-code-list (e.g. ["US"]).
    City/subdivision areas carry iso-3166-2-code-list (e.g. ["KR-11"]),
    from which the country code is extracted. Falls back to area name
    alone when no ISO code is present in the search result.
    """
    if not area:
        return None
    name = area.get("name", "")
    if not name:
        return None

    iso1 = area.get("iso-3166-1-code-list", [])
    if iso1:
        return f"{name}, {iso1[0]}"

    # Subdivision code like "KR-11" — extract the country prefix
    iso2 = area.get("iso-3166-2-code-list", [])
    if iso2:
        country_code = iso2[0].split("-")[0]
        return f"{name}, {country_code}"

    # No ISO code in search result — country of origin is unknown to our code;
    # return just the city name and let the LLM infer country from other signals.
    return name


def fetch_artist_origin(artist_name: str) -> dict:
    """
    Fetch area and begin_area for an artist from MusicBrainz.

    Searches by artist name, takes the top result, and returns structured
    geographic data as a prior for LLM geo_origin reasoning.

    Parameters
    ----------
    artist_name : str
        Artist name (as returned by Spotify).

    Returns
    -------
    dict
        {"area": "Seoul, KR", "begin_area": "Seoul, KR"} on success.
        {"area": None, "begin_area": None} on lookup failure or no match.
    """
    try:
        result = musicbrainzngs.search_artists(artist=artist_name, limit=1)
        artists = result.get("artist-list", [])
        if not artists:
            return _EMPTY

        # Top search result is taken as the match. Name collisions (e.g. two
        # artists both named "Adele") are a known limitation of this prototype.
        artist = artists[0]
        return {
            "area":       _format_area(artist.get("area")),
            "begin_area": _format_area(artist.get("begin-area")),
        }

    except musicbrainzngs.WebServiceError as e:
        print(f"[musicbrainz] Warning: could not fetch origin for '{artist_name}': {e}")
        return _EMPTY
