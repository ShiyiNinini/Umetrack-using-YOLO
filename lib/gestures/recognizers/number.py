"""
Gesture recognizer for gestures number_1 / number_2 / number_3

classify_number(landmarks) decides the number for one hand (with a reason).
NumberRecognizer adds a hold time so the engine only reports steady poses.

How it decides:
1. Each finger (index, middle, ring, pinky) is:
     extended - curl <= 0.18 and extension ratio >= 0.90
     curled - curl >= 0.25 and extension ratio <= 0.80
     ambiguous - anything in between -> no number (avoids flicker)
2. The thumb is "out" if straight (>= 150 deg) and far from the palm
   (>= 0.80 palm widths); otherwise "in".
3. Finger pattern -> number:
     number_1 = index
     number_2 = index + middle
     number_3 = index + middle + ring
              or thumb + index + middle (only if allow_thumb_three=True; off by default
              because from the back of the hand a hidden thumb is often misread as out,
              which turned a real "2" into "3")
   Anything else -> None.
4. The thumb no longer blocks number_1 / number_2 (thumb_blocks_one_two=False).
   From the back of the hand the tracker reads a tucked thumb as "out" in most
   frames, which rejected most real 1s and 2s.
5. number_3 is also accepted when the pinky is only partly curled
   (curl >= number3_min_pinky_curl) and the thumb is not far out
   (palm distance < number3_max_thumb_distance). With the ring finger up, the
   tracker rarely sees the pinky fully curl, so it fell in the ambiguous zone.
   NumberRecognizer accepts this relaxed 3 only while the palm is nearly still
   (< number3_relaxed_max_palm_speed_mm_s): a moving open hand looks the same,
   and swiping triggered false zoom-outs in the AR demo.

Thresholds are set in NumberConfig. They are provisional and should be
tuned on T265 recordings using tools/number_gestures_test.py.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
from numbers import Real
import numpy as np
from ..schema import GestureProposal, HandFeatures
from .finger_geometry import all_finger_features, thumb_features

EXTENDED, CURLED, AMBIGUOUS = "extended", "curled", "ambiguous"
FINGERS = ("index", "middle", "ring", "pinky")

_E, _C = EXTENDED, CURLED
# (index, middle, ring, pinky) pattern -> gesture, when the thumb is IN.
THUMB_IN_TEMPLATES = {
    (_E, _C, _C, _C): "number_1",
    (_E, _E, _C, _C): "number_2",
    (_E, _E, _E, _C): "number_3",
}
# Pattern for the thumb+index+middle "three", when the thumb is OUT.
THUMB_OUT_THREE = (_E, _E, _C, _C)


@dataclass(frozen=True)
class NumberConfig:
    """Thresholds (unit-free except degrees). Provisional, tune on T265 data."""
    max_extended_curl: float = 0.18 
    min_extended_ratio: float = 0.90
    min_curled_curl: float = 0.25
    max_curled_ratio: float = 0.80
    min_thumb_angle_deg: float = 150.0
    min_thumb_palm_distance: float = 0.80
    allow_thumb_three: bool = False  # see module docstring: misread thumb turns "2" into "3"
    thumb_blocks_one_two: bool = False  # True = old rule: thumb out rejects 1 and 2
    number3_min_pinky_curl: float = 0.10  # pinky "not straight" for the relaxed number_3
    number3_max_thumb_distance: float = 1.0  # open hand has the thumb further out (~1.2)
    number3_relaxed_max_palm_speed_mm_s: float = 150.0  # relaxed 3 only while nearly still

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key in ("allow_thumb_three", "thumb_blocks_one_two"):
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be True or False")
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        # The gaps between these pairs are the "ambiguous" dead zone.
        if not self.max_extended_curl < self.min_curled_curl:
            raise ValueError("max_extended_curl must be below min_curled_curl")
        if not self.max_curled_ratio < self.min_extended_ratio:
            raise ValueError("max_curled_ratio must be below min_extended_ratio")


def finger_state(curl, extension_ratio, config):
    if curl <= config.max_extended_curl and extension_ratio >= config.min_extended_ratio:
        return EXTENDED
    if curl >= config.min_curled_curl and extension_ratio <= config.max_curled_ratio:
        return CURLED
    return AMBIGUOUS


def thumb_is_out(thumb, config):
    return bool(thumb["thumb_angle_deg"] >= config.min_thumb_angle_deg and thumb["thumb_palm_distance"] >= config.min_thumb_palm_distance)


def classify_number(landmarks, config = None):
    """
    Classify one hand. Returns a dict:
    gesture : "number_1" / "number_2" / "number_3" / None
    reason : short explanation of the decision (for debugging)
    finger_states : {"index": "extended", ...}
    thumb_out : True / False
    """
    config = config or NumberConfig()
    fingers = all_finger_features(landmarks)
    thumb = thumb_features(landmarks)
    states = {name: finger_state(fingers[name]["curl"], fingers[name]["extension_ratio"], config)
              for name in FINGERS}
    out = thumb_is_out(thumb, config)
    result = {"gesture": None, "reason": "", "finger_states": states, "thumb_out": out}

    # Relaxed 3 only where the strict rule fails: a clearly curled pinky keeps the normal path.
    if (states["index"] == states["middle"] == states["ring"] == EXTENDED
            and states["pinky"] != CURLED
            and fingers["pinky"]["curl"] >= config.number3_min_pinky_curl
            and thumb["thumb_palm_distance"] < config.number3_max_thumb_distance):
        result.update(gesture="number_3", reason="three_relaxed_pinky")
        return result

    unsure = [name for name in FINGERS if states[name] == AMBIGUOUS]
    if unsure:
        result["reason"] = "ambiguous: " + ", ".join(unsure)
        return result

    pattern = tuple(states[name] for name in FINGERS)
    if out:
        # Checked first: its finger pattern is the same as number_2's.
        if config.allow_thumb_three and pattern == THUMB_OUT_THREE:
            result.update(gesture="number_3", reason="thumb_index_middle")
            return result
        if config.thumb_blocks_one_two or pattern not in THUMB_IN_TEMPLATES:
            result["reason"] = "thumb_out_no_match"
            return result
    if pattern in THUMB_IN_TEMPLATES:
        result.update(gesture=THUMB_IN_TEMPLATES[pattern], reason="pattern_match")
    else:
        result["reason"] = "no_template"
    return result


# Step 6: recognizer for the GestureEngine
class NumberRecognizer:
    """
    A recognizer for identifying number gestures.
    One instance per hand & engine creates and resets instances.
 
    Timeline for one held pose (all times in seconds, from features.timestamp_s):
 
        rules match number_2  -> "candidate" (timer starts)
        held for >= hold_s    -> "active" on EVERY frame while it stays matched
        rules give a different number -> timer restarts as a new candidate
        rules give None, clear non-match (fist, open palm...) -> None at once
        rules give None only because a finger is ambiguous, while active
            -> stay "active" for up to release_s (grace), then None
 
    The grace period stops a confirmed pose flickering off for one noisy frame.
    It never applies before the pose is confirmed, and never to a clear
    different pose.
 
    score is 1.0: a rule-match indicator, not a probability.
    """
 
    def __init__(self, hold_s: float = 0.15, release_s: float = 0.10,
                 config: NumberConfig | None = None):
        for name, value in (("hold_s", hold_s), ("release_s", release_s)):
            if isinstance(value, bool) or not isinstance(value, Real) \
                    or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0 (seconds)")
        self.hold_s = float(hold_s) # provisional, validate on recordings
        self.release_s = float(release_s) 
        self.config = config or NumberConfig()
        self.last_decision = None # classify_number() output for debugging
        self.reset()
 
    def reset(self) -> None:
        self._gesture = None # gesture currently being held
        self._started_at = None # when the current hold started
        self._last_match = None # last time the rules matched it
        self._active = False # has it passed hold_s?
 
    def _proposal(self) -> GestureProposal:
        return GestureProposal(gesture=self._gesture, kind="static",
                               phase="active" if self._active else "candidate",
                               score=1.0, started_at_s=self._started_at)
 
    def update(self, features: HandFeatures) -> GestureProposal | None:
        now = features.timestamp_s
        try:
            decision = classify_number(features.landmarks_world_mm, self.config)
        except (ValueError, TypeError, OverflowError):
            # A collapsed tracked finger is a nonmatch, not a pipeline failure.
            self.reset()
            self.last_decision = {"gesture": None, "reason": "invalid_geometry"}
            return None
        self.last_decision = decision
        gesture = decision["gesture"]
        velocity = features.palm_velocity_world_mm_s
        if (decision["reason"] == "three_relaxed_pinky" and velocity is not None
                and np.linalg.norm(velocity) > self.config.number3_relaxed_max_palm_speed_mm_s):
            # A swiping open hand matches the relaxed 3; treat it as a clear non-match.
            self.reset()
            self.last_decision = dict(decision, gesture=None, reason="three_relaxed_moving")
            return None
 
        if gesture is None:
            in_grace = (self._active
                        and decision["reason"].startswith("ambiguous")
                        and now - self._last_match <= self.release_s)
            if in_grace:
                return self._proposal()
            self.reset()
            return None
 
        if gesture != self._gesture: # new pose / a different number gestures
            self._gesture, self._started_at, self._active = gesture, now, False
        self._last_match = now
        if now - self._started_at >= self.hold_s:
            self._active = True
        return self._proposal()
    