"""Turning raw MediaPipe hand landmarks into comparable feature vectors."""

import math
from typing import List, Sequence

import numpy as np

LANDMARK_COUNT = 21
WRIST = 0
MIDDLE_FINGER_MCP = 9

# MediaPipe's z is inferred depth rather than a real measurement, and it is
# noticeably noisier than x and y. Measured on the sample data, halving its
# weight cut the spread between poses of the same gesture by about a fifth
# without throwing the depth cue away entirely.
Z_WEIGHT = 0.5

Landmarks = Sequence[Sequence[float]]


class InvalidLandmarks(ValueError):
    pass


def validate(landmarks: Landmarks) -> List[List[float]]:
    if len(landmarks) != LANDMARK_COUNT:
        raise InvalidLandmarks(
            "expected %d landmarks, got %d" % (LANDMARK_COUNT, len(landmarks))
        )

    validated = []

    for point in landmarks:
        if len(point) != 3:
            raise InvalidLandmarks("every landmark needs exactly x, y and z")

        validated.append([float(value) for value in point])

    return validated


def normalize(landmarks: Landmarks) -> np.ndarray:
    """Build a 63-dim vector that describes the hand's shape and nothing else.

    Raw MediaPipe coordinates depend on where the hand is, how far away it is and
    how it is tilted, so comparing them directly would mostly measure "did you
    hold your hand in the same spot at the same angle". Three steps remove that:

    1. move the wrist to the origin      (position invariance)
    2. divide by the hand's own size     (distance invariance)
    3. rotate the wrist->knuckle bone up (in-plane tilt invariance)

    Without step 3 the same fist held at 0 deg and 45 deg lands far apart, which
    was exactly what made the sample data in gestures.csv look like two clusters.
    """
    points = np.asarray(validate(landmarks), dtype=np.float64)

    points = points - points[WRIST]

    # Wrist -> middle finger knuckle is a stable proxy for hand size; fall back to
    # the furthest landmark if that bone happens to be degenerate.
    bone = points[MIDDLE_FINGER_MCP]
    scale = float(np.linalg.norm(bone))

    if scale < 1e-6:
        scale = float(np.max(np.linalg.norm(points, axis=1)))

    if scale < 1e-6:
        raise InvalidLandmarks("landmarks collapse to a single point")

    points = points / scale

    # Rotate in the image plane so the knuckle bone always points "up". When the
    # hand points straight at the camera that bone nearly vanishes in xy and its
    # direction is meaningless, so leave the orientation alone in that case.
    bone = points[MIDDLE_FINGER_MCP]
    planar_length = math.hypot(float(bone[0]), float(bone[1]))

    if planar_length > 1e-3:
        angle = math.atan2(float(bone[0]), -float(bone[1]))
        cos_a = math.cos(-angle)
        sin_a = math.sin(-angle)

        rotation = np.array([[cos_a, sin_a], [-sin_a, cos_a]])
        points = np.hstack([points[:, :2] @ rotation, points[:, 2:]])

    points[:, 2] *= Z_WEIGHT

    return points.flatten()
