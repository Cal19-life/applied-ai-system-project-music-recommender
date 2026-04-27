# Music Recommendation System — Project Spec

## Goal
Build a Python CLI prototype that recommends songs to a user based on a
multi-dimensional "subjective taste vector", combining Spotify's measurable
audio features with LLM-inferred cultural/style labels.

---

## Architecture Overview

Four sequential pipeline stages:

1. **Data ingestion + enrichment** (`ingestion/`)
2. **Labeling + vector construction** (`labeling/`)
3. **Matching + recommendation** (`recommender/`)
4. **Vocabulary management** (`labeling/vocabulary_manager.py`)

---

## Signal Hierarchy Reference

Each metadata source has a primary role for specific dimensions.
Semantic Spotify fields (`artist_genres`, `album_label`, `available_markets`)
never lead — they always corroborate. The LLM prompt encodes this hierarchy
explicitly so the LLM knows which evidence to weight per dimension.

| Dimension           | Primary Signal                          | Corroborating Signal                        |
|---------------------|-----------------------------------------|---------------------------------------------|
| `geo_origin`        | MusicBrainz `area` / `begin_area`      | Spotify `album_label`, `available_markets`  |
| `scene_era`         | Last.fm tags + `release_year`           | Spotify `artist_genres`, `album_label`      |
| `community_context` | Last.fm tags                            | Spotify `artist_genres`, `album_label`      |
| `music_style`       | Spotify audio features (numeric)        | Last.fm tags, Spotify `artist_genres`       |

**Notes:**
- MusicBrainz is scoped to `geo_origin` only. It does not inform `music_style`
  — geographic association is too weak a sonic signal and risks stereotyping.
- Last.fm tags are listener-generated and often describe sound directly
  ("bedroom pop", "dreamy", "lo-fi") — making them the bridge between
  community context and `music_style` where relevant.
- Spotify audio features (energy, valence, tempo, danceability, acousticness,
  instrumentalness) are the primary and most reliable signal for `music_style`
  because they measure actual sonic properties rather than cultural associations.

---

## Stage 1 — Data Ingestion (`ingestion/`)

### 1a. Spotify API client (`ingestion/spotify_client.py`)
- Authenticate via Spotify Web API (client credentials flow)
- Given a list of track IDs or a playlist ID, fetch:
  - `track.name`, `track.id`
  - `artist.name`, `artist.id`, `artist.genres[]`
  - `album.label`, `album.release_date`, `available_markets[]`
- Audio features: `energy`, `valence`, `tempo`, `danceability`,
  `acousticness`, `instrumentalness`, `speechiness`
- Return as list of flat dicts

### 1b. Last.fm tag fetcher (`ingestion/lastfm_client.py`)
- Given artist name + track name, fetch top 5 user-generated tags
  from Last.fm API
- Primary signal for `scene_era` and `community_context`
- Captures both online (TikTok viral, anime/gaming) and offline
  (Bronx, New Orleans brass, Lagos street) cultural scenes
- Return as list of strings per track

### 1c. MusicBrainz client (`ingestion/musicbrainz_client.py`)
- Given artist name, fetch structured `area` and `begin_area` fields
  from the MusicBrainz API
- Primary signal for `geo_origin` only — editorially maintained,
  more reliable than Last.fm for city/country of cultural origin
- Used as a structured prior fed to the LLM before it reasons about
  `geo_origin` — so the LLM refines a known value rather than guessing
- Does NOT inform `music_style` — geographic association is too indirect
  a sonic signal
- Return as dict: `{"area": "Seoul, KR", "begin_area": "Seoul, KR"}`
- On lookup failure, return `{"area": None, "begin_area": None}`

### 1d. Data model (`ingestion/models.py`)
- **Extend or alias the existing `Song` class** with the following
  additional fields (provide the existing `Song` class definition to
  Copilot Agent as context before implementing):
  - Spotify audio features: `energy`, `valence`, `tempo`, `danceability`,
    `acousticness`, `instrumentalness`, `speechiness` (all numeric)
  - `artist_genres: list[str]`
  - `album_label: str | None`
  - `available_markets: list[str]`
  - `release_date: str`
  - `lastfm_tags: list[str]`
  - `mb_area: str | None`
  - `mb_begin_area: str | None`
- Include a `to_dict()` method for serialization

---

## Stage 2 — Labeling (`labeling/`)

### 2a. LLM labeler (`labeling/llm_labeler.py`)
- Use **Gemini Flash** (1.5 or 2.0) via the Google Generative AI SDK
  as the default LLM (free tier, ~1500 req/day sufficient for prototype)
- If labeling quality is poor for niche non-Western cultural contexts,
  swap to Claude via a one-file change in this module
- For each `Song`, construct a prompt that:
  - Provides all metadata fields from Stage 1
  - Instructs the LLM to assign values for exactly 4 dimensions,
    choosing from the constrained vocabulary defined in 2b
  - For each dimension, if no vocabulary entry fits, respond with
    `"other: [your label]"` — short, lowercase, hyphen-separated
    (e.g. `"other: cumbia-electronica"`)
  - Instructs the LLM to respond in JSON only, no preamble
  - **Explicitly encodes the signal hierarchy** (see prompt template below)
- Parse JSON response into a `GenreVector` dataclass
- On parse failure, retry up to `LABEL_RETRY_COUNT` times (see `config.py`),
  then assign `"uncertain"` to failed fields

#### Prompt template:
```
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
- Audio features: energy={energy}, valence={valence}, tempo={tempo},
  danceability={danceability}, acousticness={acousticness},
  instrumentalness={instrumentalness}

Vocabulary options:
- geo_origin: {GEO_ORIGINS}
- scene_era: {SCENE_ERAS}
- community_context: {COMMUNITY_CONTEXTS}
- music_style: {MUSIC_STYLES}

Vocabulary options:
- geo_origin: {GEO_ORIGINS}
- scene_era: {SCENE_ERAS}
- community_context: {COMMUNITY_CONTEXTS}
- music_style: {MUSIC_STYLES}
```

### 2b. Constrained vocabulary (`labeling/vocabulary.py`)
- Fixed lists for each of the 4 label dimensions — starting points,
  grow via promotion report in Stage 4:

```python
GEO_ORIGINS = [
    "Seoul, KR", "Tokyo, JP", "Lagos, NG", "Atlanta, US",
    "London, UK", "New York, US", "Los Angeles, US",
    "São Paulo, BR", "Mumbai, IN", "Paris, FR",
    "Accra, GH", "Medellín, CO", "Jamaica",
    "uncertain"
]

SCENE_ERAS = [
    "1990s US hip-hop", "2nd-gen kpop", "3rd-gen kpop",
    "UK garage", "SoundCloud rap", "City pop Japan",
    "Afrobeats 2010s", "indie folk 2000s", "hyperpop",
    "bedroom pop", "New Orleans jazz", "1970s funk",
    "uncertain"
]

COMMUNITY_CONTEXTS = [
    "kpop stan", "anime/gaming", "indie blog",
    "street/barrio", "TikTok viral", "mainstream radio",
    "jazz/soul enthusiast", "EDM festival",
    "Christian/gospel community", "uncertain"
]

MUSIC_STYLES = [
    "bubble pop", "trap production", "live-band rock",
    "lo-fi beat", "orchestral pop", "dancehall",
    "soft rock ballad", "synth-driven electronic",
    "acoustic folk", "drill", "afropop",
    "uncertain"
]
```

### 2c. Full track vector (`labeling/vector_builder.py`)
- Combine `GenreVector` (4 LLM labels) with Spotify numeric audio features
  into a `TrackVector` dataclass:
  - Numeric fields (normalize all to 0–1):
    - `energy`, `valence`, `danceability`, `acousticness`,
      `instrumentalness` — already 0–1 from Spotify
    - `tempo` — divide by `TEMPO_NORM_DIVISOR` (defined in `config.py`,
      default 200; named constant for easy adjustment and readability)
  - Categorical fields: `geo_origin`, `scene_era`,
    `community_context`, `music_style`, `language`
- Save all TrackVectors to `data/track_vectors.json`

---

## Stage 3 — Matching + Recommendation (`recommender/`)

### 3a. User preference input (`recommender/user_input.py`)
- CLI prompt asking user to specify preferences using the same
  constrained vocabulary from 2b:
  - "Preferred music styles (pick from list):"
  - "Preferred cultural origins (pick from list):"
  - "Preferred scene/era (pick from list):"
  - "Community context (pick from list):"
  - Numeric sliders (0–1 float input): `energy`, `valence`,
    `tempo` range, `danceability`, `acousticness`
- Return as `UserPreferenceVector` dataclass

### 3b. Semantic matcher (`recommender/matcher.py`)
- **Categorical dimensions**: use a single LLM call (Gemini Flash)
  to score semantic similarity (0.0–1.0) between user preference
  labels and each track's labels, per dimension.
  - Example: user says `"soft rock ballad"`, track is
    `"live-band rock"` → 0.7
  - Prompt should request a JSON response of similarity scores only
- **Numeric dimensions**: compute normalized Euclidean distance per
  feature, convert to similarity score (1 - distance)
- **Final score** = weighted average (adjust constants at top of file):

```python
WEIGHTS = {
    "music_style":       0.25,
    "scene_era":         0.20,
    "geo_origin":        0.15,
    "community_context": 0.15,
    "numeric_features":  0.25,  # averaged across all numeric dims
}
```

### 3c. Recommendation output (`recommender/output.py`)
- Sort tracks by final score descending
- Print top N recommendations (default N=10) to CLI showing:
  - Track name, artist
  - Final score (rounded to 2 decimal places)
  - Which categorical dimensions matched well (score > 0.7),
    flagged with a ✓

---

## Stage 4 — Vocabulary Management (`labeling/vocabulary_manager.py`)

### Purpose
Track `"other:"` labels emitted by the LLM across runs, count how
many distinct songs trigger each label, and surface candidates for
manual promotion into the fixed vocabulary when a threshold is reached.

### Constants (defined in `config.py`)
```python
PROMOTION_THRESHOLD  = 20                                # distinct songs required before flagging
OTHER_LABELS_FILE    = Path("data/other_labels.jsonl")   # append-only log
VOCAB_ADDITIONS_FILE = Path("data/vocab_additions.json") # promotion candidates
```

### `append_other_labels(track_vectors: list[dict]) -> None`
- After each labeling run, scan all TrackVectors for values matching
  `"other: ..."` pattern
- Append one JSON line per occurrence to `other_labels.jsonl`:
  `{"dimension": "music_style", "value": "cumbia-electronica", "track_id": "..."}`
- Never rewrites the file — append-only

### `check_and_promote_labels() -> dict[str, list[str]]`
- Read full `other_labels.jsonl`, count unique track_ids per
  (dimension, value) pair — deduplicates so one track contributes
  count 1 per label, preventing a single noisy track from inflating counts
- Skip labels already present in `vocab_additions.json`
- For any label where unique track count >= `PROMOTION_THRESHOLD`:
  - Add to `vocab_additions.json` (merged, not overwritten)
  - Print a CLI promotion report
- Returns dict of newly promoted labels this run, keyed by dimension
- **Does NOT auto-edit `vocabulary.py`** — user manually reviews
  `vocab_additions.json` and adds entries themselves

### CLI promotion report format
```
📋 Vocabulary promotion report:
   The following 'other' labels have reached PROMOTION_THRESHOLD songs
   and have been written to data/vocab_additions.json.
   Review and manually add them to labeling/vocabulary.py to activate:

   [music_style]  →  "cumbia-electronica"
   [geo_origin]   →  "Nairobi, KE"
```

### Integration in `main.py`
```python
from labeling.vocabulary_manager import append_other_labels, check_and_promote_labels

append_other_labels(track_vectors)   # log other-labels from this run
check_and_promote_labels()           # surface any newly threshold-crossing labels
```

---

## Adaptive Batch Expansion (in `main.py`)

Rather than labeling all songs upfront, the pipeline runs in batches
and only expands if recommendation quality is insufficient.

### Logic
```
1. Sample a batch of BATCH_SIZE songs from the source playlist
2. Run Stage 2 (label + build vectors) on the batch
3. Run Stage 3 (match + score) on the labeled batch
4. If median score of top-N results < EXPANSION_SCORE_THRESHOLD:
       sample another batch → label → match → merge scores → re-rank
   Else:
       output recommendations and stop
5. Always run Stage 4 (vocab management) at the end of every run
```

### Constants (in `config.py`)
```python
BATCH_SIZE                = 50     # songs per ingestion + labeling batch
EXPANSION_SCORE_THRESHOLD = 0.6    # median top-N score below which another batch is pulled
```

---

## Project Structure

```
music_recommender/
├── ingestion/
│   ├── spotify_client.py
│   ├── lastfm_client.py
│   ├── musicbrainz_client.py       # geo_origin structured prior only
│   └── models.py                   # extends existing Song class
├── labeling/
│   ├── llm_labeler.py              # Gemini Flash; signal hierarchy encoded in prompt
│   ├── vocabulary.py
│   ├── vector_builder.py
│   └── vocabulary_manager.py       # other-label tracking + promotion
├── recommender/
│   ├── user_input.py               # includes acousticness slider
│   ├── matcher.py
│   └── output.py
├── data/
│   ├── track_vectors.json          # persisted after labeling run
│   ├── other_labels.jsonl          # append-only other-label log
│   └── vocab_additions.json        # human-review promotion candidates
├── main.py                         # adaptive batch expansion loop
├── config.py                       # all constants (see below)
└── requirements.txt
```

### `config.py` constants
```python
from pathlib import Path

# API keys
SPOTIFY_CLIENT_ID     = ""
SPOTIFY_CLIENT_SECRET = ""
LASTFM_API_KEY        = ""
GOOGLE_API_KEY        = ""
# MusicBrainz requires no key — respect 1 req/sec rate limit

# Pipeline
BATCH_SIZE                = 50
EXPANSION_SCORE_THRESHOLD = 0.6
N_RESULTS                 = 10

# Labeling
LABEL_RETRY_COUNT  = 1
TEMPO_NORM_DIVISOR = 200   # adjust if tempo range of your data differs

# Vocabulary management
PROMOTION_THRESHOLD  = 20
OTHER_LABELS_FILE    = Path("data/other_labels.jsonl")
VOCAB_ADDITIONS_FILE = Path("data/vocab_additions.json")

# Matching weights (must sum to 1.0)
WEIGHTS = {
    "music_style":       0.25,
    "scene_era":         0.20,
    "geo_origin":        0.15,
    "community_context": 0.15,
    "numeric_features":  0.25,
}
```

---

## Tech Stack
- Python 3.10+
- `spotipy` — Spotify API wrapper
- `google-generativeai` — Gemini Flash API client
- `musicbrainzngs` — MusicBrainz API client (handles rate limiting)
  - IMPORTANT: "While musicbrainzngs is a valid library, the library requires explicit rate limit configuration and doesn't automatically handle rate limiting to the 1 req/sec mentioned in line 416. Developers should be aware they need to implement throttling logic."
- `requests` — Last.fm API calls
- `dataclasses` + `json` — data modeling and persistence
- No web framework, no database, no frontend

---

## API Keys Required
- Spotify Web API — free, client credentials flow
- Last.fm API — free
- Google AI Studio (Gemini) — free tier, ~1500 req/day
- MusicBrainz — no key required; rate limit: 1 req/sec

---

## Implementation Order (for Copilot Agent)
1. `config.py` + `requirements.txt`
2. `ingestion/models.py` ← **provide existing `Song` class as context**
3. `ingestion/spotify_client.py`
4. `ingestion/lastfm_client.py`
5. `ingestion/musicbrainz_client.py`
6. `labeling/vocabulary.py`
7. `labeling/llm_labeler.py`
8. `labeling/vector_builder.py`
9. `labeling/vocabulary_manager.py`
10. `recommender/user_input.py`
11. `recommender/matcher.py`
12. `recommender/output.py`
13. `main.py`

---

## Known Limitations (acknowledged, not in scope)
- Vocabulary lists are manually curated — grow via promotion report
- No consistency validation at scale (manual spot-check only)
- LLM labeling not cached between runs
  (stretch goal: cache by track_id in `data/label_cache.json`)
- No handling of songs with no Last.fm tags (fallback: empty list)
- No handling of songs with no MusicBrainz match
  (fallback: pass `None` values to LLM, let it infer from other signals)
- Gemini Flash may underperform on niche non-Western cultural contexts —
  swap `llm_labeler.py` to Claude if labeling quality is poor for
  specific regions (one-file change)
- Adaptive expansion loop does not deduplicate songs across batches —
  ensure source playlist is shuffled before sampling
