"""One versioned input contract shared by dataset preparation and deployment."""

import numpy as np

from .geometry import FEATURE_VERSION, unit

VECTOR_VERSION = "umetrack_thumb_input_v1"
MODES = ("geometry12", "coordinates64", "combined75")
GEOMETRY_NAMES = tuple(
    [name + "_curl" for name in ("index", "middle", "ring", "pinky")]
    + [name + "_extension_ratio" for name in ("index", "middle", "ring", "pinky")]
    + ["thumb_angle_deg", "thumb_tip_palm_distance", "thumb_index_tip_distance",
       "thumb_up_cosine"]
)
COORDINATE_NAMES = tuple(f"local_{index}_{axis}" for index in range(21) for axis in "xyz")


def feature_names(mode="geometry12"):
    if mode == "geometry12":
        return GEOMETRY_NAMES
    if mode == "coordinates64":
        return COORDINATE_NAMES + ("thumb_up_cosine",)
    if mode == "combined75":
        return COORDINATE_NAMES + GEOMETRY_NAMES
    raise ValueError(f"Unknown input mode: {mode}")


def model_input(features, up_world, mode="geometry12"):
    """No labels, slot IDs, handedness IDs or rule predictions enter the vector.

    Both hands use identical formulas. Local coordinates are not mirrored;
    coordinate-based models must be trained on examples from both hands.
    """
    names = feature_names(mode)
    if features.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Unsupported landmark feature version")
    up = unit(up_world)
    direction = unit(features["thumb_direction_world"])
    q = float(np.clip(np.dot(direction, up), -1, 1))
    if mode != "coordinates64":
        geometry = np.array([features["scalars"][key] for key in GEOMETRY_NAMES[:-1]] + [q], dtype=float)
    if mode != "geometry12":
        local = np.asarray(features["landmarks_local_normalized"], dtype=float)
        if local.shape != (21, 3):
            raise ValueError("Expected 21x3 local normalized landmarks")
        local = local.reshape(-1)  # landmark-major order: 0x,0y,0z,...,20z
    values = geometry if mode == "geometry12" else (
        np.concatenate((local, [q])) if mode == "coordinates64" else np.concatenate((local, geometry))
    )
    if values.shape != (len(names),) or not np.isfinite(values).all():
        raise ValueError("Invalid model input vector")
    return {"version": VECTOR_VERSION, "mode": mode, "names": list(names), "values": values.tolist()}
