"""Single-click recognizer: thumb-index pinch followed by release.

Physical definition (V1 assumption -- confirm with the team, see guide Section 10):
    The thumb fingertip (landmark 0) and index fingertip (landmark 1) come together
    (pinch) and then separate again (release). One click is emitted on the release
    edge, only if the pinch lasted a plausible "tap" duration.

State machine:
    DISARMED  --(fingers open)-------------------------------> READY
    READY     --(pinch closes)-------------------------------> PINCHED   (candidate)
    READY     --(pinch closes while palm moves too fast)-----> DISARMED  (no click)
    PINCHED   --(release within [min_pinch_s, max_pinch_s])--> COOLDOWN  (completed, once)
    PINCHED   --(held longer than max_pinch_s / hand moves)--> DISARMED  (no click)
    PINCHED   --(release sooner than min_pinch_s)------------> READY     (no click; flicker)
    COOLDOWN  --(cooldown_s elapsed and fingers open)--------> READY

Why DISARMED at start: if the hand first appears already pinched, releasing it must
not count as a click, because the closing half of the action was never observed.
The same applies to a pinch that closed during fast palm motion.

Distances use `landmarks_normalized`, i.e. units of palm width (norm(p8 - p17)),
so the thresholds are independent of hand size and distance from the camera.
Hysteresis (close < open) prevents chatter around a single threshold.

All threshold defaults are illustrative starting points and have NOT been
validated on T265 or Rift S recordings. Log `pinch_distance()` during real
pinches before tuning them.
"""
from __future__ import annotations

import math

import numpy as np

from meta_gesture.core.schema import GestureProposal, HandFeatures

THUMB_TIP = 0
INDEX_TIP = 1

_DISARMED = "disarmed"
_READY = "ready"
_PINCHED = "pinched"
_COOLDOWN = "cooldown"


class SingleClickRecognizer:
    def __init__(
        self,
        close_threshold: float = 0.25,
        open_threshold: float = 0.45,
        min_pinch_s: float = 0.04,
        max_pinch_s: float = 0.60,
        cooldown_s: float = 0.15,
        max_palm_speed_mm_s: float | None = None,
    ):
        """
        Args:
            close_threshold: thumb-index tip distance (palm widths) at or below which
                the fingers count as pinched.
            open_threshold: distance (palm widths) at or above which the fingers count
                as open. Must be greater than close_threshold.
            min_pinch_s: shortest pinch accepted as a click (seconds); filters
                single-frame tracking flicker.
            max_pinch_s: longest pinch accepted as a click (seconds); longer holds are
                treated as a hold/grab, not a click.
            cooldown_s: minimum time after a click before the next one can start.
            max_palm_speed_mm_s: optional. If set, a pinch is cancelled when the palm
                moves faster than this (mm/s), which helps avoid clicks during swipes.
        """
        if not 0.0 < close_threshold < open_threshold:
            raise ValueError("require 0 < close_threshold < open_threshold")
        if not 0.0 <= min_pinch_s < max_pinch_s:
            raise ValueError("require 0 <= min_pinch_s < max_pinch_s")
        if cooldown_s < 0.0:
            raise ValueError("cooldown_s must be nonnegative")
        if max_palm_speed_mm_s is not None and max_palm_speed_mm_s <= 0.0:
            raise ValueError("max_palm_speed_mm_s must be positive or None")

        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.min_pinch_s = min_pinch_s
        self.max_pinch_s = max_pinch_s
        self.cooldown_s = cooldown_s
        self.max_palm_speed_mm_s = max_palm_speed_mm_s
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self._state = _DISARMED
        self._pinch_started_at: float | None = None
        self._last_click_at: float | None = None
        self._min_distance = math.inf

    # ------------------------------------------------------------------ features
    @staticmethod
    def pinch_distance(features: HandFeatures) -> float:
        """Thumb-tip to index-tip distance in palm-width units."""
        pts = features.landmarks_normalized
        return float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP]))

    def _palm_too_fast(self, features: HandFeatures) -> bool:
        if self.max_palm_speed_mm_s is None:
            return False
        velocity = features.palm_velocity_world_mm_s
        if velocity is None:  # No history yet: not evidence of fast motion.
            return False
        return float(np.linalg.norm(velocity)) > self.max_palm_speed_mm_s

    def _score(self) -> float:
        """How clearly the pinch closed: 1.0 at contact, 0.0 at the close threshold.

        A heuristic confidence, not a calibrated probability.
        """
        if not math.isfinite(self._min_distance):
            return 1.0
        return float(np.clip(1.0 - self._min_distance / self.close_threshold, 0.0, 1.0))

    # ------------------------------------------------------------------ update
    def update(self, features: HandFeatures) -> GestureProposal | None:
        now = features.timestamp_s
        distance = self.pinch_distance(features)
        is_closed = distance <= self.close_threshold
        is_open = distance >= self.open_threshold

        if self._state == _DISARMED:
            if is_open:
                self._state = _READY
            return None

        if self._state == _COOLDOWN:
            cooled = self._last_click_at is None or now - self._last_click_at >= self.cooldown_s
            if cooled and is_open:
                self._state = _READY
            elif cooled and is_closed:
                # Re-pinched without a clear reopen: wait for a real release.
                self._state = _DISARMED
            return None

        if self._state == _READY:
            if is_closed:
                if self._palm_too_fast(features):
                    # The closing edge happened mid-motion; require a reopen first.
                    self._state = _DISARMED
                    return None
                self._state = _PINCHED
                self._pinch_started_at = now
                self._min_distance = distance
                return self._candidate()
            return None

        # _PINCHED
        if self._pinch_started_at is None:
            raise RuntimeError("pinched state without a start time")
        held = now - self._pinch_started_at
        self._min_distance = min(self._min_distance, distance)

        if held > self.max_pinch_s or self._palm_too_fast(features):
            # Long hold or moving hand: not a click. Require a release before rearming.
            self._clear_pinch()
            self._state = _DISARMED if not is_open else _READY
            return None

        if is_open:
            started_at = self._pinch_started_at
            score = self._score()
            self._clear_pinch()
            if held < self.min_pinch_s:
                self._state = _READY  # Too brief: tracking flicker.
                return None
            self._state = _COOLDOWN
            self._last_click_at = now
            return GestureProposal(
                gesture="single_click",
                kind="dynamic",
                phase="completed",
                score=score,
                started_at_s=started_at,
            )

        # Still closed, or inside the hysteresis band: the pinch continues.
        return self._candidate()

    # ------------------------------------------------------------------ helpers
    def _candidate(self) -> GestureProposal:
        return GestureProposal(
            gesture="single_click",
            kind="dynamic",
            phase="candidate",
            score=self._score(),
            started_at_s=self._pinch_started_at,
        )

    def _clear_pinch(self) -> None:
        self._pinch_started_at = None
        self._min_distance = math.inf
