"""
LLM labeler for assigning 4-dimensional style labels to songs.

Uses Gemini Flash via the Google Generative AI SDK as the default LLM
(free tier, ~1500 req/day — sufficient for prototype batch sizes).
If labeling quality is poor for niche non-Western cultural contexts,
swap to Claude by replacing the model initialization below (one-file change).

The prompt explicitly encodes the signal hierarchy from the spec so the LLM
weights each metadata source correctly per dimension.

Entry points:
    label_song(song)   -> GenreVector
    label_songs(songs) -> list[GenreVector]
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import GOOGLE_API_KEY, ANTHROPIC_API_KEY, LABEL_RETRY_COUNT
from labeling.vocabulary import GEO_ORIGINS, SCENE_ERAS, COMMUNITY_CONTEXTS, MUSIC_STYLES
from ingestion.models import Song

from google import genai
import anthropic

_GEMINI_MODEL = "gemini-2.0-flash"
_CLAUDE_MODEL = "claude-sonnet-4-6"

_gemini_client = genai.Client(api_key=GOOGLE_API_KEY)
_claude_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def _call_gemini(prompt: str) -> str:
    """Call Gemini Flash and return the raw response text."""
    response = _gemini_client.models.generate_content(
        model=_GEMINI_MODEL, contents=prompt
    )
    return response.text


def _call_claude(prompt: str) -> str:
    """Call Claude Sonnet and return the raw response text."""
    message = _claude_client.messages.create(
        model=_CLAUDE_MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


# Swap this assignment to change the active LLM (one-line change)
_call_active_llm = _call_gemini

_PROMPT_TEMPLATE = """\
You are a music cultural analyst. Given the following song metadata,
assign a value for each of the 4 dimensions below.
Choose from the provided vocabulary list for each dimension.
If no entry fits well, respond with "other: [short-lowercase-label]".
Respond in JSON only, no preamble.

Use the following signal hierarchy when reasoning:

- geo_origin: Use MusicBrainz area/begin_area as your primary signal.
  Use Spotify album_label and available_markets as corroborating signals.
  If MusicBrainz and Spotify signals conflict, prefer MusicBrainz
  and flag as uncertain if conflict is strong.

- scene_era: Use Last.fm tags + release_year as your primary signal.
  Use Spotify artist_genres and album_label as corroborating signals.

- community_context: Use Last.fm tags as your primary signal.
  Use Spotify artist_genres and album_label as corroborating signals.

- music_style: Use the Spotify audio features (energy, valence, tempo,
  danceability, acousticness, instrumentalness) as your PRIMARY signal.
  Use Last.fm tags and Spotify artist_genres as secondary confirmation only.
  Audio features take precedence over genre labels for this dimension.
  Do NOT use MusicBrainz data to inform music_style.

Metadata:
- Artist: {artist_name}
- Spotify genres: {artist_genres}
- Album label: {album_label}
- Release year: {release_year}
- Last.fm tags: {lastfm_tags}
- Available markets: {available_markets}
- MusicBrainz origin: {mb_area} / {mb_begin_area}
- Audio features: energy={energy}, valence={valence}, tempo={tempo},\
 danceability={danceability}, acousticness={acousticness},\
 instrumentalness={instrumentalness}

Vocabulary options:
- geo_origin: {GEO_ORIGINS}
- scene_era: {SCENE_ERAS}
- community_context: {COMMUNITY_CONTEXTS}
- music_style: {MUSIC_STYLES}
"""


@dataclass
class GenreVector:
    """4-dimensional cultural/style label assigned by the LLM for one song."""
    geo_origin:        str
    scene_era:         str
    community_context: str
    music_style:       str


def _build_prompt(song: Song) -> str:
    """Populate the prompt template with all metadata fields from a Song."""
    release_year = song.release_date[:4] if song.release_date else "unknown"
    return _PROMPT_TEMPLATE.format(
        artist_name=song.artist,
        artist_genres=", ".join(song.artist_genres) if song.artist_genres else "none",
        album_label=song.album_label or "none",
        release_year=release_year,
        lastfm_tags=", ".join(song.lastfm_tags) if song.lastfm_tags else "none",
        available_markets=", ".join(song.available_markets) if song.available_markets else "none",
        mb_area=song.mb_area or "unknown",
        mb_begin_area=song.mb_begin_area or "unknown",
        energy=song.energy,
        valence=song.valence,
        tempo=song.tempo_bpm,
        danceability=song.danceability,
        acousticness=song.acousticness,
        instrumentalness=song.instrumentalness,
        GEO_ORIGINS=", ".join(GEO_ORIGINS),
        SCENE_ERAS=", ".join(SCENE_ERAS),
        COMMUNITY_CONTEXTS=", ".join(COMMUNITY_CONTEXTS),
        MUSIC_STYLES=", ".join(MUSIC_STYLES),
    )


def _parse_response(text: str) -> dict:
    """
    Parse the LLM's text response as JSON.

    Strips markdown code fences (```json ... ```) if present, since
    Gemini Flash sometimes wraps JSON responses in them despite instructions.
    """
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # Remove opening fence (```json or ```) and closing fence (```)
        text = "\n".join(lines[1:-1])
    return json.loads(text)


def label_song(song: Song) -> GenreVector:
    """
    Call the LLM to assign style labels to a single song.

    Retries up to LABEL_RETRY_COUNT times on JSON parse failure.
    Returns all "uncertain" if every attempt fails.

    Parameters
    ----------
    song : Song
        Fully enriched Song with Spotify, Last.fm, and MusicBrainz fields.

    Returns
    -------
    GenreVector
        4-dimensional label. Any dimension that cannot be parsed is "uncertain".
    """
    prompt = _build_prompt(song)
    last_exc = None

    for attempt in range(LABEL_RETRY_COUNT + 1):
        try:
            data = _parse_response(_call_active_llm(prompt))
            return GenreVector(
                geo_origin=        data.get("geo_origin",        "uncertain"),
                scene_era=         data.get("scene_era",         "uncertain"),
                community_context= data.get("community_context", "uncertain"),
                music_style=       data.get("music_style",       "uncertain"),
            )
        except (json.JSONDecodeError, AttributeError, genai.errors.APIError, anthropic.APIError) as e:
            last_exc = e
            if attempt < LABEL_RETRY_COUNT:
                print(f"[labeler] Parse failed for '{song.title}' "
                      f"(attempt {attempt + 1}/{LABEL_RETRY_COUNT + 1}), retrying...")

    print(f"[labeler] Warning: all attempts failed for '{song.title}': {last_exc}")
    return GenreVector(
        geo_origin="uncertain",
        scene_era="uncertain",
        community_context="uncertain",
        music_style="uncertain",
    )


def label_songs(songs: list) -> list:
    """
    Label a batch of songs, returning one GenreVector per song.

    Parameters
    ----------
    songs : list[Song]

    Returns
    -------
    list[GenreVector]
    """
    return [label_song(song) for song in songs]
