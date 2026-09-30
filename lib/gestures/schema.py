"""Public data contract for real-time gesture recognition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from numbers import Integral

import numpy as np

SUPPORTED_GESTURES = frozenset({
    "swipe_left", "swipe_right", "single_click",
    "thumbs_up", "thumbs_down", "number_1", "number_2", "number_3",
})
STATIC_GESTURES = frozenset({"thumbs_up", "thumbs_down", "number_1", "number_2", "number_3"})
DYNAMIC_GESTURES = frozenset({"swipe_left", "swipe_right", "single_click"})


def _readonly_array(value: Any, *, shape: tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.array(value, dtype=np.float64, copy=True)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"expected array shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("landmark arrays must contain only finite values")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class HandSample:
    hand_id: int
    handedness: str | None
    segment_id: int
    valid: bool
    landmarks_world_mm: np.ndarray | None

    def __post_init__(self) -> None:
        for name in ("hand_id", "segment_id"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
            object.__setattr__(self, name, int(value))
        if self.handedness not in (None, "left", "right"):
            raise ValueError("handedness must be left, right or None")
        if self.landmarks_world_mm is not None:
            object.__setattr__(self, "landmarks_world_mm", _readonly_array(self.landmarks_world_mm, shape=(21, 3)))
        if self.valid and self.landmarks_world_mm is None:
            raise ValueError("valid hand samples require 21x3 landmarks")


@dataclass(frozen=True)
class TrackingFrame:
    frame_id: int
    timestamp_s: float
    hands: tuple[HandSample, ...]
    coordinate_frame: str = "left_camera"
    landmark_layout: str = "umetrack_21"

    def __post_init__(self) -> None:
        object.__setattr__(self, "hands", tuple(self.hands))
        if isinstance(self.frame_id, bool) or not isinstance(self.frame_id, Integral) or self.frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        object.__setattr__(self, "frame_id", int(self.frame_id))
        if not np.isfinite(self.timestamp_s):
            raise ValueError("timestamp_s must be finite")
        object.__setattr__(self, "timestamp_s", float(self.timestamp_s))
        if not isinstance(self.coordinate_frame, str) or not self.coordinate_frame:
            raise ValueError("coordinate_frame must be a nonempty string")
        if self.landmark_layout != "umetrack_21":
            raise ValueError("only umetrack_21 landmark layout is supported")
        if any(not isinstance(hand, HandSample) for hand in self.hands):
            raise ValueError("hands must contain HandSample values")
        if len({h.hand_id for h in self.hands}) != len(self.hands):
            raise ValueError("duplicate hand_id in frame")


@dataclass(frozen=True)
class HandFeatures:
    hand_id: int
    handedness: str | None
    segment_id: int
    timestamp_s: float
    valid: bool
    landmarks_world_mm: np.ndarray
    landmarks_normalized: np.ndarray
    palm_position_world_mm: np.ndarray
    palm_velocity_world_mm_s: np.ndarray | None
    frame_id: int = 0
    coordinate_frame: str = "left_camera"

    def __post_init__(self) -> None:
        for name in ("landmarks_world_mm", "landmarks_normalized"):
            object.__setattr__(self, name, _readonly_array(getattr(self, name), shape=(21, 3)))
        for name in ("palm_position_world_mm", "palm_velocity_world_mm_s"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _readonly_array(getattr(self, name), shape=(3,)))


@dataclass(frozen=True)
class GestureProposal:
    gesture: str
    kind: str
    phase: str
    score: float = 1.0
    started_at_s: float | None = None


@dataclass(frozen=True)
class GestureState:
    hand_id: int
    gesture: str
    score: float
    since_s: float | None = None


@dataclass(frozen=True)
class GestureEvent:
    event_id: int
    hand_id: int
    gesture: str
    timestamp_s: float
    score: float
    started_at_s: float | None = None


@dataclass(frozen=True)
class GestureResult:
    frame_id: int
    timestamp_s: float
    states: tuple[GestureState, ...] = ()
    events: tuple[GestureEvent, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "schema_version": "gesture_result_v1",
            "frame_id": self.frame_id,
            "timestamp_s": self.timestamp_s,
            "states": [s.__dict__.copy() for s in self.states],
            "events": [e.__dict__.copy() for e in self.events],
        }
