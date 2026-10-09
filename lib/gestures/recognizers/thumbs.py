"""Shared-interface adapter for the mathematical thumbs baseline."""
from __future__ import annotations

import numpy as np

from lib.landmark_features.geometry import unit
from ..schema import GestureProposal, HandFeatures
from ..thumbs import ThumbConfig
from ..thumb_math import REALTIME_THUMB_CONFIG, classify_thumb_pose


class ThumbsRecognizer:
    """One instance per hand. Default up is native camera -Y, not gravity.

    The engine owns tracking/segment/gap resets. This class owns pose confirmation
    and release, and applies the refined real-time rules. Offline baseline rules are unchanged.
    """

    def __init__(
        self, up_world=(0, -1, 0), *, coordinate_frame: str = "left_camera",
        config: ThumbConfig | None = None,
    ) -> None:
        self.up_world = unit(up_world)
        if not isinstance(coordinate_frame, str) or not coordinate_frame.strip():
            raise ValueError("coordinate_frame must be explicit")
        self.coordinate_frame = coordinate_frame
        self.config = config or REALTIME_THUMB_CONFIG
        self.reset()

    def reset(self) -> None:
        self._candidate = None
        self._started_at = None
        self._active = False
        self._last_match = None

    def update(self, features: HandFeatures) -> GestureProposal | None:
        if features.coordinate_frame != self.coordinate_frame:
            raise ValueError("Thumb recognizer up vector and input coordinate frame do not match")
        if not features.valid or not np.isfinite(features.timestamp_s):
            self.reset()
            return None
        try:
            # Shared normalized coordinates preserve rotation; our versioned model
            # inputs instead use a palm-local frame. Always start from raw points.
            decision = classify_thumb_pose(
                features.landmarks_world_mm, self.up_world, self.config,
                retaining=self._candidate if self._active else None)
        except (ValueError, TypeError, OverflowError):
            self.reset()
            return None
        label = decision["raw_label"]
        if label == "other":
            # A confirmed pose survives brief misses (release_seconds); never before confirmation,
            # and never once the hand is clearly open (3+ fingers not curled).
            open_fingers = sum(not ok for name, ok in decision["gates"].items() if name.endswith("_curled"))
            if (self._active and open_fingers < 3
                    and features.timestamp_s - self._last_match <= self.config.release_seconds):
                return GestureProposal(gesture=self._candidate, kind="static", phase="active",
                                       score=1.0, started_at_s=self._started_at)
            self.reset()
            return None
        self._last_match = features.timestamp_s
        if label != self._candidate:
            self._candidate = label
            self._started_at = features.timestamp_s
            self._active = False
        phase = "active" if features.timestamp_s - self._started_at + 1e-12 >= self.config.hold_seconds else "candidate"
        self._active = phase == "active"
        # score=1 indicates a rule match, not a calibrated probability.
        return GestureProposal(
            gesture=label,
            kind="static",
            phase=phase,
            score=1.0,
            started_at_s=self._started_at,
        )
