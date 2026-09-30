"""Shared-interface adapter for the mathematical thumbs baseline."""

import numpy as np

from lib.landmark_features.geometry import extract_features as extract_thumb_geometry, unit
from ..schema import GestureProposal, HandFeatures
from ..thumbs import ThumbConfig, classify_features


class ThumbsRecognizer:
    """One instance per hand. Default up is native camera -Y, not gravity.

    The engine owns tracking/segment/gap resets. This class owns pose confirmation
    and release, and reuses the same mathematics as offline feature export.
    """

    def __init__(self, up_world=(0, -1, 0), *, coordinate_frame="left_camera", config=None):
        self.up_world = unit(up_world)
        if not isinstance(coordinate_frame, str) or not coordinate_frame:
            raise ValueError("coordinate_frame must be explicit")
        self.coordinate_frame = coordinate_frame
        self.config = config or ThumbConfig()
        self.reset()

    def reset(self):
        self._candidate = None
        self._started_at = None

    def update(self, features: HandFeatures):
        if features.coordinate_frame != self.coordinate_frame:
            raise ValueError("Thumb recognizer up vector and input coordinate frame do not match")
        if not features.valid or not np.isfinite(features.timestamp_s):
            self.reset()
            return None
        try:
            # Shared normalized coordinates preserve rotation; our versioned model
            # inputs instead use a palm-local frame. Always start from raw points.
            geometry = extract_thumb_geometry(features.landmarks_world_mm)
            decision = classify_features(geometry, self.up_world, self.config)
        except (ValueError, TypeError, OverflowError):
            self.reset()
            return None
        label = decision["raw_label"]
        if label == "other":
            self.reset()
            return None
        if label != self._candidate:
            self._candidate = label
            self._started_at = features.timestamp_s
        phase = "active" if features.timestamp_s - self._started_at + 1e-12 >= self.config.hold_seconds else "candidate"
        # score=1 indicates a rule match, not a calibrated probability.
        return GestureProposal(label, "static", phase, score=1.0, started_at_s=self._started_at)
