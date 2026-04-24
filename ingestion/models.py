import sys
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

# src/ is not an installable package, so we add it to the path explicitly
# so ingestion modules can reuse the existing Song class without duplication.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from recommender import Song as _BaseSong


@dataclass
class Song(_BaseSong):
    """
    Extends the base Song with Spotify audio features, Last.fm tags,
    MusicBrainz origin data, and album metadata needed for LLM labeling.

    Inherited from base Song:
        id, title, artist, genre, mood,
        energy, tempo_bpm, valence, danceability, acousticness

    New fields added here correspond to Spotify API field names.
    Spotify's `tempo` maps to the inherited `tempo_bpm` during ingestion
    (the Spotify client sets tempo_bpm=track["tempo"]).
    """
    # Additional Spotify audio features (all 0-1 from Spotify, except tempo_bpm)
    instrumentalness: float = 0.0
    speechiness: float = 0.0

    # Spotify metadata
    artist_genres: list = field(default_factory=list)      # list[str]
    album_label: Optional[str] = None
    available_markets: list = field(default_factory=list)  # list[str]
    release_date: str = ""
    language: Optional[str] = None

    # Enrichment signals
    lastfm_tags: list = field(default_factory=list)        # list[str]
    mb_area: Optional[str] = None
    mb_begin_area: Optional[str] = None

    def to_dict(self) -> dict:
        """Serialize all fields to a flat dict suitable for JSON persistence."""
        return asdict(self)
