"""
Combines LLM-assigned GenreVector labels with Spotify numeric audio features
into a single TrackVector per song, then persists all vectors to disk.

Numeric features are normalized to 0-1 before storage so the matcher can
compute Euclidean distances without unit mismatch.

Entry points:
    build_vector(song, genre_vector)    -> TrackVector
    build_vectors(songs, genre_vectors) -> list[TrackVector]
    save_vectors(track_vectors)         -> None
"""

import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import TEMPO_NORM_DIVISOR
from ingestion.models import Song
from labeling.llm_labeler import GenreVector

_OUTPUT_FILE = Path("data/track_vectors.json")


@dataclass
class TrackVector:
    """
    Full representation of a track for matching and recommendation.

    Numeric fields are all normalized to 0-1.
    Categorical fields are raw LLM label strings (or "uncertain").
    """
    # Identifiers
    track_id: str
    title:    str
    artist:   str

    # Categorical dimensions (from GenreVector)
    geo_origin:        str
    scene_era:         str
    community_context: str
    music_style:       str

    # Numeric dimensions (normalized to 0-1)
    energy:           float
    valence:          float
    danceability:     float
    acousticness:     float
    instrumentalness: float
    tempo_norm:       float  # tempo_bpm / TEMPO_NORM_DIVISOR


def build_vector(song: Song, genre_vector: GenreVector) -> TrackVector:
    """
    Construct a TrackVector from a fully enriched Song and its GenreVector.

    tempo_bpm is divided by TEMPO_NORM_DIVISOR (default 200) to bring it
    into 0-1 range. All other audio features are already 0-1 from Spotify.

    Parameters
    ----------
    song : Song
        Fully enriched song with Spotify audio features populated.
    genre_vector : GenreVector
        LLM-assigned labels for the 4 cultural/style dimensions.

    Returns
    -------
    TrackVector
    """
    return TrackVector(
        track_id=          str(song.id),
        title=             song.title,
        artist=            song.artist,
        geo_origin=        genre_vector.geo_origin,
        scene_era=         genre_vector.scene_era,
        community_context= genre_vector.community_context,
        music_style=       genre_vector.music_style,
        energy=            song.energy,
        valence=           song.valence,
        danceability=      song.danceability,
        acousticness=      song.acousticness,
        instrumentalness=  song.instrumentalness,
        tempo_norm=        song.tempo_bpm / TEMPO_NORM_DIVISOR,
    )


def build_vectors(songs: list, genre_vectors: list) -> list:
    """
    Build a TrackVector for each song in a batch.

    Parameters
    ----------
    songs : list[Song]
    genre_vectors : list[GenreVector]
        Must be the same length and order as songs.

    Returns
    -------
    list[TrackVector]
    """
    return [build_vector(song, sv) for song, sv in zip(songs, genre_vectors)]


def save_vectors(track_vectors: list) -> None:
    """
    Serialize all TrackVectors to data/track_vectors.json.

    Overwrites the file on each call — the full labeled set for the current
    pipeline run is always written fresh. Creates data/ if it does not exist.

    Parameters
    ----------
    track_vectors : list[TrackVector]
    """
    _OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    records = [asdict(tv) for tv in track_vectors]
    with open(_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"[vector_builder] Saved {len(records)} track vectors to {_OUTPUT_FILE}")
