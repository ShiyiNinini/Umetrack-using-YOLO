"""
Finger geometry for the gestures number_1 / number_2 / number_3 recognizer

Input: one hand's (21, 3) UmeTrack landmarks (e.g. HandFeatures.landmarks_world_mm
or landmarks_normalized)
All outputs are unit-free so both give the same result.
Inputs are only read, never modified. NumPy only (no PyTorch or camera needed).

Contents:
    LANDMARK_INDEX, FINGER_CHAINS, THUMB_CHAIN - UmeTrack landmark order
    angle(a, b, c) - angle at joint b, in degrees (180 = straight)
    finger_features() - PIP/DIP angles, curl, extension ratio for one finger
    all_finger_features() - the same for index, middle, ring and pinky
    palm_width() - index-to-pinky knuckle distance (the hand's size ruler)
    thumb_features() - thumb angle and tip distances, divided by palm width

Kept beside number.py so the shared lib/gestures/features.py is not touched.
If the team agrees on these formulas, this module can move into features.py.
"""

from __future__ import annotations

import numpy as np

# Step 1: UmeTrack landmark order
LANDMARK_INDEX = {
    "thumb_tip": 0,
    "index_tip": 1,
    "middle_tip": 2,
    "ring_tip": 3,
    "pinky_tip": 4,
    "wrist": 5,
    "thumb_intermediate": 6,
    "thumb_distal": 7,
    "index_mcp": 8, # "Index proximal frame"  = knuckle
    "index_pip": 9, # "Index intermediate frame"
    "index_dip": 10, # "Index distal frame"
    "middle_mcp": 11,
    "middle_pip": 12,
    "middle_dip": 13,
    "ring_mcp": 14,
    "ring_pip": 15,
    "ring_dip": 16,
    "pinky_mcp": 17,
    "pinky_pip": 18,
    "pinky_dip": 19,
    "palm_center": 20,
}

# Each non-thumb finger as a chain from knuckle to tip: (MCP, PIP, DIP, TIP).
# The bend at PIP uses points (MCP, PIP, DIP); the bend at DIP uses (PIP, DIP, TIP).
FINGER_CHAINS = {
    name: tuple(LANDMARK_INDEX[f"{name}_{part}"] for part in ("mcp", "pip", "dip", "tip"))
    for name in ("index", "middle", "ring", "pinky")
}

# The thumb only has one usable joint in UmeTrack: (intermediate, distal, tip).
THUMB_CHAIN = (LANDMARK_INDEX["thumb_intermediate"],
               LANDMARK_INDEX["thumb_distal"],
               LANDMARK_INDEX["thumb_tip"])


# Step 2: angle between two bones
def unit(vector):
    """Return vector / |vector|. Raises ValueError for a zero-length or bad vector."""
    v = np.asarray(vector, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite 3D vector")
    length = np.linalg.norm(v)
    if length < 1e-8:
        raise ValueError("Zero-length vector: two landmarks are at the same place")
    return v / length


def angle(a, b, c):
    """
    Interior angle at point b, in DEGREES, between bones b->a and b->c.

        theta = arccos( (u . v) / (|u| |v|) ),  u = a - b,  v = c - b

    A straight finger gives 180 deg; a right-angle bend gives 90 deg.
    np.clip guards against tiny rounding errors pushing the cosine past +-1,
    which would make arccos return NaN.
    """
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    u, v = unit(a - b), unit(c - b)
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))))


# Step 3: per-finger features (index, middle, ring, pinky)
def check_landmarks(landmarks):
    """Return landmarks as a (21, 3) float array, or raise ValueError."""
    points = np.asarray(landmarks, dtype=float)
    if points.shape != (21, 3):
        raise ValueError(f"Expected landmarks of shape (21, 3), got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("Landmarks contain NaN or infinite values")
    return points


def finger_features(landmarks, name):
    """
    Bend features for one finger ("index", "middle", "ring" or "pinky").

    pip_angle_deg : angle at the PIP joint, from (MCP, PIP, DIP). 180 = straight.
    dip_angle_deg : angle at the DIP joint, from (PIP, DIP, TIP). 180 = straight.
    curl          : 1 - (pip + dip) / 360
                    0.0 = straight, 0.5 = both joints bent 90 deg,
                    1.0 = both joints folded completely back.
    extension_ratio : |TIP - MCP| / (sum of the three bone lengths)
                    1.0 = straight; smaller when the finger curls, because the
                    tip comes back towards the knuckle.

    All four values are unit-free, so hand size and distance from the camera
    do not change them.
    """
    points = check_landmarks(landmarks)
    mcp, pip, dip, tip = (points[i] for i in FINGER_CHAINS[name])

    pip_angle = angle(mcp, pip, dip)
    dip_angle = angle(pip, dip, tip)
    curl = 1.0 - (pip_angle + dip_angle) / 360.0

    bones = (np.linalg.norm(pip - mcp) + np.linalg.norm(dip - pip)
             + np.linalg.norm(tip - dip))
    extension_ratio = float(np.linalg.norm(tip - mcp) / bones)

    return {
        "pip_angle_deg": pip_angle,
        "dip_angle_deg": dip_angle,
        "curl": curl,
        "extension_ratio": extension_ratio,
    }


def all_finger_features(landmarks):
    """finger_features for all four non-thumb fingers, keyed by finger name."""
    points = check_landmarks(landmarks)
    return {name: finger_features(points, name) for name in FINGER_CHAINS}


# Step 4: thumb features
# The thumb is different from the other fingers:
# UmeTrack gives only 3 thumb points (intermediate, distal, tip), so there is only ONE usable joint angle,not two.
# The thumb folds sideways across the palm, so "straight" is not enough: a straight thumb lying flat
# against the palm is still "tucked". So we measure its bend AND how far its tip is from the palm
def palm_width(landmarks):
    """
    Distance from index knuckle to pinky knuckle: the hand's size ruler.

    Dividing distances by this makes them unit-free, so a small or large hand,
    near or far from the camera, gives the same numbers.
    """
    points = check_landmarks(landmarks)
    width = float(np.linalg.norm(points[LANDMARK_INDEX["index_mcp"]]
                                 - points[LANDMARK_INDEX["pinky_mcp"]]))
    if width < 1e-6:
        raise ValueError("Palm width is zero: index and pinky knuckles overlap")
    return width


def thumb_features(landmarks):
    """
    Thumb bend and position features.

    thumb_angle_deg      : angle at the thumb's distal joint, from
                           (intermediate, distal, tip). 180 = straight.
    thumb_palm_distance  : |thumb tip - palm centre| / palm width.
                           Large = thumb sticking out; small = tucked in.
    thumb_index_distance : |thumb tip - index knuckle| / palm width.
                           Small when the thumb is folded over the index side.
    """
    points = check_landmarks(landmarks)
    intermediate, distal, tip = (points[i] for i in THUMB_CHAIN)
    width = palm_width(points)
    palm_centre = points[LANDMARK_INDEX["palm_center"]]
    index_knuckle = points[LANDMARK_INDEX["index_mcp"]]
    return {
        "thumb_angle_deg": angle(intermediate, distal, tip),
        "thumb_palm_distance": float(np.linalg.norm(tip - palm_centre) / width),
        "thumb_index_distance": float(np.linalg.norm(tip - index_knuckle) / width),
    }