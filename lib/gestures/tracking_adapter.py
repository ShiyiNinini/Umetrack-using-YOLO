"""Adapt accepted realtime tracking diagnostics without importing camera/torch code."""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .schema import HandSample, TrackingFrame


class TrackingAdapter:
    """One adapter per stream; explicit timestamps are capture-clock seconds.

    Runtime slots 0/1 are configured left/right, not inferred detector classes.
    Recovery, malformed samples and absence break each hand's temporal segment.
    """

    def __init__(self, coordinate_frame: str = "left_camera"):
        self.coordinate_frame = coordinate_frame
        self._segments = {0: 0, 1: 0}
        self._valid = {0: False, 1: False}

    def reset(self):
        for hand in self._segments:
            self._segments[hand] += 1
            self._valid[hand] = False

    def from_result(self, result, *, timestamp_s: float) -> TrackingFrame:
        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite capture-clock seconds")
        # Use diagnostics directly: no JSON serialization in the realtime path.
        diagnostics = result.diagnostics.get("hands", {})
        samples = []
        for hand in (0, 1):
            item = diagnostics.get(str(hand), diagnostics.get(hand, {}))
            if not isinstance(item, Mapping):
                item = {}
            points = None
            try:
                array = np.asarray(item.get("landmarks"), dtype=np.float64)
                if array.shape == (21, 3) and np.isfinite(array).all():
                    points = array.copy()
                    points.flags.writeable = False
            except (TypeError, ValueError):
                pass
            valid = bool(item.get("tracked", False)
                         and item.get("lifecycle") == "tracking"
                         and not item.get("suspect", True)
                         and points is not None)
            if self._valid[hand] and not valid:
                self._segments[hand] += 1
            self._valid[hand] = valid
            samples.append(HandSample(
                hand_id=hand, handedness="left" if hand == 0 else "right",
                segment_id=self._segments[hand], valid=valid,
                landmarks_world_mm=points if valid else None,
            ))
        return TrackingFrame(frame_id=result.frame_index, timestamp_s=float(timestamp_s),
                             hands=tuple(samples), coordinate_frame=self.coordinate_frame)
