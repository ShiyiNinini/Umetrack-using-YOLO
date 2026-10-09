"""Normalized real-time thumb shape and direction rules.
Thresholds are provisional; distance to a skeleton is not physical skin contact.
"""
import numpy as np
from lib.landmark_features.geometry import extract_features
from lib.gestures.thumbs import ThumbConfig, classify_features

# Live T265 values (Oct 2026). Upside down, the tracker sees a fist as looser than it is:
# the pinky plus one other finger often dipped below the curl gate, which cancelled most
# thumbs-down frames. The mean-curl floor still rejects open hands and number poses
# (two straight fingers bring the mean to ~0.25). Thumbs-up shares these finger rules.
REALTIME_THUMB_CONFIG = ThumbConfig(
    min_finger_curl=0.28, max_finger_extension=0.85,
    max_uncurled_fingers=2, min_mean_finger_curl=0.30, release_seconds=0.30)
FINGERS = ("index", "middle", "ring", "pinky")


def relative_down_direction(points):
    """Camera XY-plane angle from MCP->PIP mean toward camera down.

    Negative angle is the downward side, independent of which side the hand
    enters from. Return None for an ambiguous or foreshortened reference.
    """
    p = np.asarray(points, dtype=float)
    bones = p[[9, 12, 15, 18]] - p[[8, 11, 14, 17]]
    lengths = np.linalg.norm(bones, axis=1)
    if np.any(lengths <= 1e-8):
        return None
    mean = (bones / lengths[:, None]).mean(axis=0)
    # Reject cancellation and near camera-depth directions before projection.
    if np.linalg.norm(mean) < .5 or np.linalg.norm(mean[:2]) < .25:
        return None
    k = mean[:2] / np.linalg.norm(mean[:2])
    # A near-vertical reference cannot define a reliable downward side.
    if abs(k[0]) < .2:
        return None
    down_side = np.array([-k[1], k[0]]) * np.sign(k[0])
    thumb = p[0] - p[6]
    length = np.linalg.norm(thumb)
    if length <= 1e-8 or np.linalg.norm(thumb[:2]) / length < .5:
        return None
    v = thumb[:2] / np.linalg.norm(thumb[:2])
    return -float(np.degrees(np.arctan2(v @ down_side, v @ k)))


def classify_thumb_pose(points, up_world=(0, -1, 0), config=None, retaining=None):
    config = config or REALTIME_THUMB_CONFIG
    f = extract_features(points)
    p = np.asarray(points, dtype=float)
    n = (p - p[5]) / f["scalars"]["palm_scale_mm"]
    # Minimum thumb-tip distance to the entire index skeleton, not only its tip.
    distances = []
    for a, b in ((8, 9), (9, 10), (10, 1)):
        edge = n[b] - n[a]
        length2 = float(edge @ edge)
        if length2 <= 1e-12:
            raise ValueError("Degenerate index segment")
        t = np.clip(float((n[0] - n[a]) @ edge) / length2, 0, 1)
        distances.append(float(np.linalg.norm(n[0] - (n[a] + t * edge))))
    clearance = min(distances)
    baseline = classify_features(f, up_world, config)
    gates = dict(baseline["gates"])
    del gates["thumb_straight"]
    # Tolerate up to max_uncurled_fingers loose fingers when the fist is curled on average.
    loose = [name for name in FINGERS if not gates[name + "_curled"]]
    mean_curl = sum(f["scalars"][name + "_curl"] for name in FINGERS) / len(FINGERS)
    if loose and len(loose) <= config.max_uncurled_fingers and mean_curl >= config.min_mean_finger_curl:
        for name in loose:
            gates[name + "_curled"] = True
    gates["thumb_index_clearance"] = clearance >= 0.35
    q = baseline["direction_cosine"]
    failed = [k for k, ok in gates.items() if not ok]
    label = "other"
    entry = config.min_direction_cosine
    release = min(0.60, entry)
    relative_angle = relative_down_direction(p)
    # This additional path uses native camera XY and cannot be applied with a
    # custom up vector. The existing 3D up/down path remains available.
    native_up = np.allclose(np.asarray(up_world) / np.linalg.norm(up_world), [0, -1, 0])
    relative_down = bool(native_up and relative_angle is not None
                         and -90.0 <= relative_angle <= -5.0 and q <= -0.40)
    # Provisional 3D fallback: does not depend on the projected knuckle axis.
    down_fallback = bool(q <= -min(entry, 0.55))
    direction_path = None
    if not failed:
        if q >= entry or (retaining == "thumbs_up" and q >= release):
            label = "thumbs_up"
            direction_path = "up_3d"
        elif q <= -entry or (retaining == "thumbs_down" and q <= -release) or relative_down or down_fallback:
            label = "thumbs_down"
            direction_path = ("down_3d_strict" if q <= -entry else
                              "down_3d_retained" if retaining == "thumbs_down" and q <= -release else
                              "down_knuckle_relative" if relative_down else "down_3d_fallback")
    return dict(raw_label=label, reason=(", ".join(failed) if failed else
                ("direction" if label == "other" else "shape_and_direction")),
                direction_cosine=q, index_clearance=clearance,
                direction_path=direction_path, down_fallback_match=down_fallback,
                relative_down_angle_deg=relative_angle, relative_down_match=relative_down,
                thumb_angle_deg=f["scalars"]["thumb_angle_deg"], gates=gates)
