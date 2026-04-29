"""
Main entry point for the music recommender pipeline.

Adaptive batch expansion loop:
  1. Prompt for a Spotify playlist ID and user preferences
  2. Fetch and shuffle all tracks from the playlist
  3. Process one BATCH_SIZE batch at a time:
       enrich (Last.fm + MusicBrainz) → label (LLM) → build vectors → score
       → merge into pool → re-rank
  4. After each batch, check if the median top-N score >= EXPANSION_SCORE_THRESHOLD
  5. Stop when threshold is met or all tracks are exhausted
  6. Print final recommendations from the full merged pool
  7. Save all TrackVectors and run vocabulary management
"""

import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import BATCH_SIZE, EXPANSION_SCORE_THRESHOLD, N_RESULTS
from ingestion.spotify_client import fetch_playlist
from ingestion.lastfm_client import fetch_tags
from ingestion.musicbrainz_client import fetch_artist_origin
from ingestion.models import Song
from labeling.llm_labeler import label_songs
from labeling.vector_builder import build_vectors, save_vectors
from labeling.vocabulary_manager import append_other_labels, check_and_promote_labels
from recommender.user_input import get_user_preferences
from recommender.matcher import score_tracks
from recommender.output import rank_tracks, print_recommendations


def _enrich_batch(raw_tracks: list[dict]) -> list[Song]:
    """
    Enrich raw Spotify track dicts with Last.fm tags and MusicBrainz origin,
    then construct Song objects.

    genre and mood are required by the inherited _BaseSong dataclass but are
    not used by any downstream stage in this pipeline; they are set to "".

    Parameters
    ----------
    raw_tracks : list[dict]
        Output of fetch_playlist() / fetch_tracks() for one batch.

    Returns
    -------
    list[Song]
    """
    songs = []
    for t in raw_tracks:
        tags   = fetch_tags(t["artist"], t["title"])
        origin = fetch_artist_origin(t["artist"])
        songs.append(Song(
            id=t["track_id"],
            title=t["title"],
            artist=t["artist"],
            genre="",           # inherited field; not used by the LLM pipeline
            mood="",            # inherited field; not used by the LLM pipeline
            energy=t.get("energy", 0.0),
            tempo_bpm=t.get("tempo_bpm", 0.0),
            valence=t.get("valence", 0.0),
            danceability=t.get("danceability", 0.0),
            acousticness=t.get("acousticness", 0.0),
            instrumentalness=t.get("instrumentalness", 0.0),
            speechiness=t.get("speechiness", 0.0),
            artist_genres=t.get("artist_genres", []),
            album_label=t.get("album_label"),
            available_markets=t.get("available_markets", []),
            release_date=t.get("release_date", ""),
            lastfm_tags=tags,
            mb_area=origin["area"],
            mb_begin_area=origin["begin_area"],
        ))
    return songs


def main() -> None:
    playlist_id = input("Enter Spotify playlist ID: ").strip()

    print("\nFetching playlist...")
    all_raw = fetch_playlist(playlist_id)
    random.shuffle(all_raw)
    print(f"  {len(all_raw)} tracks loaded and shuffled.")

    if not all_raw:
        print("Playlist is empty — nothing to recommend.")
        return

    user_pref = get_user_preferences()

    all_track_vectors = []  # accumulated across all batches for save + vocab mgmt
    all_scored        = []  # accumulated scored tuples for final ranking

    batch_num   = 0
    batch_start = 0

    while batch_start < len(all_raw):
        batch_num += 1
        batch_raw  = all_raw[batch_start : batch_start + BATCH_SIZE]
        batch_start += BATCH_SIZE

        print(f"\n[Batch {batch_num}] Enriching {len(batch_raw)} tracks...")
        songs = _enrich_batch(batch_raw)

        print(f"[Batch {batch_num}] Labeling...")
        genre_vectors = label_songs(songs)

        track_vectors = build_vectors(songs, genre_vectors)
        all_track_vectors.extend(track_vectors)

        print(f"[Batch {batch_num}] Scoring...")
        scored = score_tracks(user_pref, track_vectors)
        all_scored.extend(scored)

        ranked = rank_tracks(all_scored, N_RESULTS)
        if not ranked:
            print(f"[Batch {batch_num}] No scored tracks yet, continuing...")
            continue

        median = statistics.median(score for _, score, _ in ranked)
        print(
            f"[Batch {batch_num}] Median top-{N_RESULTS} score: {median:.2f}"
            f"  (threshold: {EXPANSION_SCORE_THRESHOLD})"
        )

        if median >= EXPANSION_SCORE_THRESHOLD:
            print(f"[Batch {batch_num}] Threshold met — stopping expansion.")
            break
    else:
        print("\n[Pipeline] All tracks exhausted without meeting threshold.")

    # Final ranking and display from the full merged pool
    final_ranked = rank_tracks(all_scored, N_RESULTS)
    print_recommendations(final_ranked)

    # Persist all vectors and surface vocabulary promotion candidates
    save_vectors(all_track_vectors)
    append_other_labels(all_track_vectors)
    check_and_promote_labels()


if __name__ == "__main__":
    main()
