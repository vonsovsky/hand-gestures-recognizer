"""kNN recognition of custom gestures against the samples stored in SQLite."""

import json
import sqlite3
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import landmarks as landmark_utils

DEFAULT_K = 5

# Threshold applies to the distance to the *closest* stored sample of the winning
# gesture. Measured by leave-one-out over the sample data, which was captured
# quite loosely and so is a pessimistic case:
#
#   threshold   recall   false accepts
#   0.8          71%       0.0%
#   1.2          86%       0.0%
#   1.6          95%       0.0%
#   2.0         100%       1.5%
#
# The nearest false accept sits at 1.70, so 1.2 buys most of the available recall
# while keeping a wide margin against noise. Page 3 exposes it as a slider.
DEFAULT_THRESHOLD = 1.2

_cache: Optional[Tuple[tuple, np.ndarray, List[int], Dict[int, str]]] = None


def _signature(connection: sqlite3.Connection) -> tuple:
    """Cheap fingerprint of the training data, so the cache refreshes itself."""
    row = connection.execute(
        """
        SELECT (SELECT COUNT(*) FROM gesture_samples)               AS sample_count,
               (SELECT COALESCE(MAX(id), 0) FROM gesture_samples)   AS max_sample,
               (SELECT COUNT(*) FROM custom_gestures)               AS gesture_count,
               (SELECT COALESCE(MAX(updated_at), '') FROM custom_gestures) AS touched
        """
    ).fetchone()

    return tuple(row)


def load_training_set(
    connection: sqlite3.Connection,
) -> Tuple[np.ndarray, List[int], Dict[int, str]]:
    """Return (vectors, gesture_id per vector, gesture id -> name)."""
    global _cache

    signature = _signature(connection)

    if _cache is not None and _cache[0] == signature:
        return _cache[1], _cache[2], _cache[3]

    names = {
        row["id"]: row["name"]
        for row in connection.execute("SELECT id, name FROM custom_gestures")
    }

    vectors: List[np.ndarray] = []
    labels: List[int] = []

    for row in connection.execute(
        "SELECT gesture_id, landmarks FROM gesture_samples ORDER BY id"
    ):
        try:
            vectors.append(landmark_utils.normalize(json.loads(row["landmarks"])))
        except (ValueError, TypeError):
            # A malformed sample should not take the whole recognizer down.
            continue

        labels.append(row["gesture_id"])

    matrix = (
        np.vstack(vectors) if vectors else np.empty((0, 3 * landmark_utils.LANDMARK_COUNT))
    )

    _cache = (signature, matrix, labels, names)

    return matrix, labels, names


def _empty_result() -> dict:
    return {
        "recognized": False,
        "reason": "no_training_data",
        "gesture_id": None,
        "gesture_name": None,
        "best_gesture_name": None,
        "distance": None,
        "mean_distance": None,
        "confidence": 0.0,
        "votes": 0,
        "k": 0,
    }


def classify(
    connection: sqlite3.Connection,
    landmarks,
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """Nearest-neighbour vote over the stored samples.

    A gesture is reported only when it both wins the vote among the k nearest
    samples *and* one of those samples is genuinely close. Without that second
    check every random hand position would be "recognized" as whatever happens to
    be least dissimilar.

    The threshold deliberately looks at the closest matching sample rather than
    the average of the k winners: a gesture recorded from several angles is
    legitimately spread out, so averaging in the far-side poses would push a good
    match over the limit.
    """
    matrix, labels, names = load_training_set(connection)

    if len(labels) == 0:
        return _empty_result()

    query = landmark_utils.normalize(landmarks)

    distances = np.linalg.norm(matrix - query, axis=1)

    effective_k = max(1, min(k, len(labels)))
    nearest = np.argpartition(distances, effective_k - 1)[:effective_k]
    nearest = nearest[np.argsort(distances[nearest])]

    # Vote, tie-broken by whichever candidate is closer overall.
    tally: Dict[int, List[float]] = {}

    for index in nearest:
        tally.setdefault(labels[index], []).append(float(distances[index]))

    winner_id, winner_distances = max(
        tally.items(), key=lambda item: (len(item[1]), -sum(item[1]))
    )

    votes = len(winner_distances)
    best_distance = min(winner_distances)
    needed_votes = (effective_k // 2) + 1

    has_majority = votes >= needed_votes
    close_enough = best_distance <= threshold
    recognized = has_majority and close_enough

    if recognized:
        reason = None
    elif has_majority:
        reason = "too_far"
    else:
        reason = "no_majority"

    return {
        "recognized": recognized,
        "reason": reason,
        "gesture_id": winner_id if recognized else None,
        "gesture_name": names.get(winner_id) if recognized else None,
        # Always reported, even when rejected, so the UI can show a live readout
        # and the threshold can be tuned by eye.
        "best_gesture_name": names.get(winner_id),
        "distance": round(best_distance, 4),
        "mean_distance": round(float(np.mean(winner_distances)), 4),
        "confidence": round(max(0.0, 1.0 - best_distance / threshold), 4)
        if threshold > 0
        else 0.0,
        "votes": votes,
        "k": effective_k,
    }
