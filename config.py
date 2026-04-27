from pathlib import Path

# API keys (fill in before running)
SPOTIFY_CLIENT_ID     = ""
SPOTIFY_CLIENT_SECRET = ""
LASTFM_API_KEY        = ""
GOOGLE_API_KEY        = "AIzaSyAOayNDuV3DV6rWgh1Ns8FyEwxh9NsKPRw"
ANTHROPIC_API_KEY     = "REDACTED"
# MusicBrainz requires no key — respect 1 req/sec rate limit

# Pipeline
BATCH_SIZE                = 50
EXPANSION_SCORE_THRESHOLD = 0.6
N_RESULTS                 = 10

# Labeling
LABEL_RETRY_COUNT  = 1
TEMPO_NORM_DIVISOR = 200  # divide raw BPM by this to normalize tempo to 0-1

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
