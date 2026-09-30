"""Shared, deterministic feature extraction for gesture recognizers."""
from __future__ import annotations

import numpy as np

from lib.landmark_features.geometry import extract_features as _extract_geometry
from .schema import HandFeatures, HandSample

WRIST = 5
PALM = 20
INDEX_PROXIMAL = 8
PINKY_PROXIMAL = 17
FINGERTIPS = (0, 1, 2, 3, 4)


def extract_hand_geometry(features: HandFeatures) -> dict:
    """Shared optional angles, curls, distances and palm-local coordinates.

    Reuse the offline geometry implementation so feature formulas cannot drift.
    Start from raw millimetre coordinates, not rotation-preserving normalized
    points. This does not mutate HandFeatures or add fields to the V1 schema.
    Degenerate geometry raises ValueError; each recognizer handles a nonmatch.
    """
    if not features.valid:
        raise ValueError("cannot extract geometry from invalid hand features")
    return _extract_geometry(features.landmarks_world_mm)


def extract_features(
    sample: HandSample,
    timestamp_s: float,
    previous: HandFeatures | None = None,
    *, frame_id: int = 0, coordinate_frame: str = "left_camera",
) -> HandFeatures:
    """Extract features without rotation or mirroring.

    Normalized landmarks are wrist-relative and scaled by the distance between
    index and pinky proximal joints. Velocity is None when no compatible
    previous sample exists.
    """
    if not sample.valid or sample.landmarks_world_mm is None:
        raise ValueError("cannot extract features from an invalid hand sample")
    raw = np.asarray(sample.landmarks_world_mm, dtype=np.float64)
    wrist = raw[WRIST]
    scale = float(np.linalg.norm(raw[INDEX_PROXIMAL] - raw[PINKY_PROXIMAL]))
    if not np.isfinite(scale) or scale <= 1e-9:
        raise ValueError("degenerate palm scale")
    normalized = (raw - wrist) / scale
    palm = raw[PALM].copy()
    velocity = None
    if previous is not None and previous.segment_id == sample.segment_id and previous.hand_id == sample.hand_id:
        dt = timestamp_s - previous.timestamp_s
        if dt > 0 and np.isfinite(dt):
            velocity = (palm - previous.palm_position_world_mm) / dt
    return HandFeatures(
        hand_id=sample.hand_id, handedness=sample.handedness,
        segment_id=sample.segment_id, timestamp_s=timestamp_s, valid=True,
        landmarks_world_mm=raw, landmarks_normalized=normalized,
        palm_position_world_mm=palm, palm_velocity_world_mm_s=velocity,
        frame_id=frame_id, coordinate_frame=coordinate_frame,
    )
