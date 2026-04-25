"""
Spotify API client for fetching track metadata and audio features.

Uses the client credentials flow (no user login required).
Entry points:
    fetch_tracks(track_ids)   — given a list of Spotify track IDs
    fetch_playlist(playlist_id) — given a Spotify playlist ID
Both return a list of flat dicts ready to construct ingestion.models.Song.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

# Spotify endpoint batch limits
_TRACK_BATCH  = 50   # sp.tracks()
_FEAT_BATCH   = 100  # sp.audio_features()
_ARTIST_BATCH = 50   # sp.artists()
_ALBUM_BATCH  = 20   # sp.albums()

# Spotify's hard cap is 10,000 tracks per playlist (100 pages × 100 tracks/page)
_MAX_PLAYLIST_PAGES = 100


def _get_client() -> spotipy.Spotify:
    """Return an authenticated Spotify client using client credentials flow."""
    auth = SpotifyClientCredentials(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
    )
    return spotipy.Spotify(auth_manager=auth)


def _chunks(lst: list, size: int):
    """Yield successive slices of `lst` of length `size`."""
    for i in range(0, len(lst), size):
        yield lst[i : i + size]


def fetch_tracks(track_ids: list[str]) -> list[dict]:
    """
    Fetch metadata and audio features for a list of Spotify track IDs.

    Makes four batched API calls:
      1. sp.tracks()         — track + simplified album + artist refs
      2. sp.artists()        — artist genres (not on simplified artist object)
      3. sp.albums()         — album label (not on simplified album object)
      4. sp.audio_features() — energy, valence, tempo, danceability, etc.

    Parameters
    ----------
    track_ids : list[str]
        Spotify track IDs (22-character alphanumeric strings).

    Returns
    -------
    list[dict]
        One flat dict per track. Tracks with no audio features are skipped.
        The dict keys match ingestion.models.Song field names directly,
        with Spotify's `tempo` renamed to `tempo_bpm`.
    """
    sp = _get_client()

    # 1. Track metadata (simplified album + artist refs included)
    raw_tracks = []
    for batch in _chunks(track_ids, _TRACK_BATCH):
        result = sp.tracks(batch)
        raw_tracks.extend(result["tracks"])
    raw_tracks = [t for t in raw_tracks if t is not None]

    if not raw_tracks:
        return []

    # 2. Artist genres — requires full artist object, batch by artist ID.
    # Only the first (primary) artist is used for multi-artist tracks;
    # secondary artists' genres are not fetched or merged.
    unique_artist_ids = list({
        t["artists"][0]["id"]
        for t in raw_tracks
        if t.get("artists")
    })
    artist_genres: dict[str, list] = {}
    for batch in _chunks(unique_artist_ids, _ARTIST_BATCH):
        result = sp.artists(batch)
        for artist in result["artists"]:
            if artist:
                artist_genres[artist["id"]] = artist.get("genres", [])

    # 3. Album label — requires full album object; simplified album omits `label`
    unique_album_ids = list({
        t["album"]["id"]
        for t in raw_tracks
        if t.get("album")
    })
    album_labels: dict[str, str | None] = {}
    for batch in _chunks(unique_album_ids, _ALBUM_BATCH):
        result = sp.albums(batch)
        for album in result["albums"]:
            if album:
                album_labels[album["id"]] = album.get("label")

    # 4. Audio features
    valid_ids = [t["id"] for t in raw_tracks]
    features_map: dict[str, dict] = {}
    for batch in _chunks(valid_ids, _FEAT_BATCH):
        result = sp.audio_features(batch)
        for feat in result:
            if feat:
                features_map[feat["id"]] = feat

    # 5. Merge into flat dicts
    records = []
    for track in raw_tracks:
        tid = track["id"]
        feat = features_map.get(tid)
        if feat is None:
            # Spotify returns no audio features for some tracks (e.g. podcasts)
            continue

        first_artist = track["artists"][0] if track.get("artists") else {}
        artist_id = first_artist.get("id", "")
        album_id = track["album"]["id"] if track.get("album") else ""

        records.append({
            "track_id":          tid,
            "title":             track["name"],
            "artist":            first_artist.get("name", ""),
            "artist_id":         artist_id,
            "artist_genres":     artist_genres.get(artist_id, []),
            "album_label":       album_labels.get(album_id),
            "release_date":      track["album"].get("release_date", "") if track.get("album") else "",
            "available_markets": track.get("available_markets", []),
            # Spotify calls this field "tempo"; renamed to match Song.tempo_bpm
            "tempo_bpm":         feat.get("tempo", 0.0),
            "energy":            feat.get("energy", 0.0),
            "valence":           feat.get("valence", 0.0),
            "danceability":      feat.get("danceability", 0.0),
            "acousticness":      feat.get("acousticness", 0.0),
            "instrumentalness":  feat.get("instrumentalness", 0.0),
            "speechiness":       feat.get("speechiness", 0.0),
        })

    return records


def fetch_playlist(playlist_id: str) -> list:
    """
    Fetch all tracks from a Spotify playlist and return their metadata
    and audio features.

    Pulls from a user-supplied Spotify playlist; for now, I can input my own
    Spotify Liked Songs playlist ID since this is a proof of concept.

    Handles Spotify's pagination (max 100 items per page) transparently,
    then delegates to fetch_tracks().

    Parameters
    ----------
    playlist_id : str
        Spotify playlist ID.

    Returns
    -------
    list[dict]
        Same format as fetch_tracks().
    """
    sp = _get_client()

    track_ids = []
    offset = 0
    limit = 100
    page_count = 0

    while page_count < _MAX_PLAYLIST_PAGES:
        page = sp.playlist_tracks(
            playlist_id,
            fields="items(track(id)),next",
            offset=offset,
            limit=limit,
        )
        for item in page.get("items", []):
            track = item.get("track")
            if track and track.get("id"):
                track_ids.append(track["id"])

        page_count += 1
        if page.get("next") is None:
            break
        offset += limit

    return fetch_tracks(track_ids)
