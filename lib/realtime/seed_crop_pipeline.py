"""Merge YOLO seed crop cameras with temporal UmeTrack pose crops."""

import numbers
from collections.abc import Mapping


_HAND_IDS = frozenset((0, 1))
_VIEW_IDS = frozenset((0, 1))


def _validate_ids(values, name):
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping")
    keys = set(values)
    if any(
        isinstance(key, (bool,))
        or not isinstance(key, numbers.Integral)
        or int(key) not in _HAND_IDS
        for key in keys
    ):
        raise ValueError(f"{name} keys must be exactly 0 or 1")
    return {int(key): value for key, value in values.items()}


def _copy_seed_crops(seed_crops, min_num_crops):
    if seed_crops is None:
        return {}
    seeds = _validate_ids(seed_crops, "seed_crops")
    copied = {}
    for hand_index, value in seeds.items():
        # YoloHandSeed exposes its mapping as ``crop_cameras``; direct per-hand
        # mappings are accepted as the runtime coordination contract as well.
        crops = getattr(value, "crop_cameras", value)
        if not isinstance(crops, Mapping):
            raise ValueError(f"seed_crops[{hand_index}] must be a mapping")
        view_keys = set(crops)
        if any(
            isinstance(key, (bool,))
            or not isinstance(key, numbers.Integral)
            or int(key) not in _VIEW_IDS
            for key in view_keys
        ):
            raise ValueError("seed crop view keys must be 0 or 1")
        if len(crops) < min_num_crops:
            raise ValueError(
                f"seed_crops[{hand_index}] has fewer than min_num_crops views"
            )
        copied[hand_index] = {int(key): camera for key, camera in crops.items()}
    return copied


def track_frame_with_seed_crops(
    tracker,
    input_frame,
    hand_model,
    previous_poses,
    seed_crops,
    camera_angles,
    min_num_crops=2,
    calibrate_scale=False,
):
    """Track one frame, replacing only explicitly seeded hands' pose crops."""
    if (
        isinstance(min_num_crops, (bool,))
        or not isinstance(min_num_crops, numbers.Integral)
        or min_num_crops <= 0
    ):
        raise ValueError("min_num_crops must be a positive integer")
    min_num_crops = int(min_num_crops)

    views = getattr(input_frame, "views", None)
    if views is None:
        raise ValueError("input_frame must provide views")
    try:
        view_count = len(views)
        angles = list(camera_angles)
    except TypeError as error:
        raise ValueError("camera_angles must match input frame views") from error
    if view_count != len(angles):
        raise ValueError("camera_angles must match input frame views")
    source_cameras = [view.camera for view in views]

    poses = _validate_ids(previous_poses, "previous_poses")
    seeds = _copy_seed_crops(seed_crops, min_num_crops)

    generated = tracker.gen_crop_cameras(
        source_cameras,
        angles,
        hand_model,
        poses,
        min_num_crops=min_num_crops,
    )
    if generated is None:
        generated = {}
    generated = _validate_ids(generated, "generated crop cameras")
    combined = {
        hand_index: dict(crops) if isinstance(crops, Mapping) else crops
        for hand_index, crops in generated.items()
    }
    for hand_index, crops in seeds.items():
        combined[hand_index] = dict(crops)

    if calibrate_scale:
        return tracker.track_frame_and_calibrate_scale(input_frame, combined)
    return tracker.track_frame(input_frame, hand_model, combined)
