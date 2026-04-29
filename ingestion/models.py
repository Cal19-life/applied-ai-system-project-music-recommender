import importlib.util
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

# Load _BaseSong directly from src/recommender.py by file path to avoid
# inserting src/ into sys.path, which conflicts with the recommender/ package.
_spec = importlib.util.spec_from_file_location(
    "_src_recommender",
    Path(__file__).resolve().parent.parent / "src" / "recommender.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_BaseSong = _mod.Song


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

    # Enrichment signals
    lastfm_tags: list = field(default_factory=list)        # list[str]
    mb_area: Optional[str] = None
    mb_begin_area: Optional[str] = None

    def to_dict(self) -> dict:
        """Serialize all fields to a flat dict suitable for JSON persistence."""
        return asdict(self)
