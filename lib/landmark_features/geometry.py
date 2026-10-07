"""Static geometry; no tracking, classification, file I/O, or PyTorch imports."""

import numpy as np

FEATURE_VERSION = "umetrack_geometry_v1"
# Ordering from lib.common.hand.LANDMARK, NOT the MediaPipe landmark convention.
LANDMARK_INDEX = {
    "thumb_tip": 0, "index_tip": 1, "middle_tip": 2, "ring_tip": 3,
    "pinky_tip": 4, "wrist": 5, "thumb_intermediate": 6, "thumb_distal": 7,
    "index_mcp": 8, "index_pip": 9, "index_dip": 10,
    "middle_mcp": 11, "middle_pip": 12, "middle_dip": 13,
    "ring_mcp": 14, "ring_pip": 15, "ring_dip": 16,
    "pinky_mcp": 17, "pinky_pip": 18, "pinky_dip": 19, "palm_center": 20,
}
FINGER_CHAINS = {
    "index": (8, 9, 10, 1), "middle": (11, 12, 13, 2),
    "ring": (14, 15, 16, 3), "pinky": (17, 18, 19, 4),
}


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite xyz vector")
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 1e-8:
        raise ValueError("Degenerate geometry: zero-length vector")
    return vector / length


def angle(a, b, c):
    """Interior angle at b, radians; a straight chain is pi."""
    return float(np.arccos(np.clip(np.dot(unit(a - b), unit(c - b)), -1, 1)))


def extract_features(landmarks_world_mm):
    """Return JSON-serializable arrays and scalars; raise on invalid geometry.

    Palm-local coordinates remove translation, positive scale and proper rotation.
    World direction is retained separately so up/down information is not lost.
    This function does not infer handedness or a gravity direction.
    """
    try:
        p = np.asarray(landmarks_world_mm, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Landmarks must be numeric shape (21, 3)") from exc
    if p.shape != (21, 3) or not np.isfinite(p).all():
        raise ValueError("Landmarks must be finite shape (21, 3)")
    wrist = p[5]
    across = p[8] - p[17]
    scale = float(np.linalg.norm(across))
    x = unit(across)
    forward = p[11] - wrist
    y = unit(forward - np.dot(forward, x) * x)
    z = unit(np.cross(x, y))
    basis = np.column_stack((x, y, z))
    local = (p - wrist) @ basis / scale
    # Different from model landmark 20: explicitly named centroid of stable points.
    palm = p[[5, 8, 11, 14, 17]].mean(axis=0)
    thumb_direction = unit(p[0] - p[6])
    scalars = {"palm_scale_mm": scale}
    for name, (a, b, c, tip) in FINGER_CHAINS.items():
        pip, dip = angle(p[a], p[b], p[c]), angle(p[b], p[c], p[tip])
        scalars[name + "_pip_angle_deg"] = float(np.degrees(pip))
        scalars[name + "_dip_angle_deg"] = float(np.degrees(dip))
        scalars[name + "_curl"] = float(1 - (pip + dip) / (2 * np.pi))
        path = sum(float(np.linalg.norm(p[j] - p[i])) for i, j in ((a, b), (b, c), (c, tip)))
        scalars[name + "_extension_ratio"] = float(np.linalg.norm(p[tip] - p[a]) / path)
    scalars["thumb_angle_deg"] = float(np.degrees(angle(p[6], p[7], p[0])))
    thumb_path = np.linalg.norm(p[7] - p[6]) + np.linalg.norm(p[0] - p[7])
    scalars["thumb_extension_ratio"] = float(np.linalg.norm(p[0] - p[6]) / thumb_path)
    scalars["thumb_tip_palm_distance"] = float(np.linalg.norm(p[0] - palm) / scale)
    scalars["thumb_index_tip_distance"] = float(np.linalg.norm(p[0] - p[1]) / scale)
    if not np.isfinite(local).all() or not all(np.isfinite(v) for v in scalars.values()):
        raise ValueError("Non-finite derived geometry")
    return {
        "feature_version": FEATURE_VERSION,
        "landmarks_world_mm": p.tolist(),
        "landmarks_local_normalized": local.tolist(),
        "wrist_world_mm": wrist.tolist(), "palm_centroid_world_mm": palm.tolist(),
        "thumb_direction_world": thumb_direction.tolist(),
        "thumb_direction_local": (thumb_direction @ basis).tolist(),
        "scalars": scalars,
    }
