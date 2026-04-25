"""
Constrained vocabulary lists for the four LLM label dimensions.

These are the starting-point values the LLM must choose from when labeling
each song. If no entry fits, the LLM responds with "other: [short-label]".

To grow these lists: run the pipeline, review data/vocab_additions.json
(populated by vocabulary_manager.py), and manually add approved entries here.
"""

GEO_ORIGINS = [
    "Seoul, KR",
    "Tokyo, JP",
    "Lagos, NG",
    "Atlanta, US",
    "London, UK",
    "New York, US",
    "Los Angeles, US",
    "São Paulo, BR",
    "Mumbai, IN",
    "Paris, FR",
    "Accra, GH",
    "Medellín, CO",
    "Jamaica",
    "uncertain",
]

SCENE_ERAS = [
    "1990s US hip-hop",
    "2nd-gen kpop",
    "3rd-gen kpop",
    "UK garage",
    "SoundCloud rap",
    "City pop Japan",
    "Afrobeats 2010s",
    "indie folk 2000s",
    "hyperpop",
    "bedroom pop",
    "New Orleans jazz",
    "1970s funk",
    "uncertain",
]

COMMUNITY_CONTEXTS = [
    "kpop stan",
    "anime/gaming",
    "indie blog",
    "street/barrio",
    "TikTok viral",
    "mainstream radio",
    "jazz/soul enthusiast",
    "EDM festival",
    "Christian/gospel community",
    "uncertain",
]

MUSIC_STYLES = [
    "bubble pop",
    "trap production",
    "live-band rock",
    "lo-fi beat",
    "orchestral pop",
    "dancehall",
    "soft rock ballad",
    "synth-driven electronic",
    "acoustic folk",
    "drill",
    "afropop",
    "uncertain",
]
