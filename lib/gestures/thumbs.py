"""Explainable thumbs baseline with independent, gap-safe per-hand state."""

from dataclasses import asdict, dataclass
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from lib.landmark_features.geometry import FINGER_CHAINS, extract_features, unit
from lib.landmark_features.vector import feature_names, model_input


@dataclass(frozen=True)
class ThumbConfig:
    # These are provisional starting values, NOT accuracy-validated thresholds.
    min_finger_curl: float = 0.35
    max_finger_extension: float = 0.80
    min_thumb_angle_deg: float = 150.0
    min_thumb_palm_distance: float = 0.75
    min_thumb_index_distance: float = 0.55
    min_direction_cosine: float = 0.70
    hold_seconds: float = 0.12
    max_gap_seconds: float = 0.25
    # Real-time only (lib/gestures/thumb_math.py, recognizers/thumbs.py); these defaults
    # keep the offline baseline unchanged. See REALTIME_THUMB_CONFIG for live values.
    max_uncurled_fingers: int = 0        # fingers allowed to fail the curl gate
    min_mean_finger_curl: float = 0.0    # ...only if the 4 fingers' mean curl reaches this
    release_seconds: float = 0.0         # keep an active thumbs pose through brief misses

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(key + " must be a finite number")
        for key in ("min_finger_curl", "max_finger_extension"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(key + " must be between 0 and 1")
        if not 0 < self.min_direction_cosine <= 1:
            raise ValueError("min_direction_cosine must be in (0, 1]")
        if not 0 <= self.min_thumb_angle_deg <= 180:
            raise ValueError("min_thumb_angle_deg must be between 0 and 180")
        if min(self.min_thumb_palm_distance, self.min_thumb_index_distance, self.hold_seconds) < 0:
            raise ValueError("Distances and hold_seconds must be nonnegative")
        if self.max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be positive")
        if self.max_uncurled_fingers not in (0, 1, 2, 3):
            raise ValueError("max_uncurled_fingers must be 0-3")
        if not 0 <= self.min_mean_finger_curl <= 1:
            raise ValueError("min_mean_finger_curl must be between 0 and 1")
        if self.release_seconds < 0:
            raise ValueError("release_seconds must be nonnegative")


def classify_features(features, up_world, config=None):
    """Return a raw decision and measured gates. No probability is fabricated."""
    config = config or ThumbConfig()
    up = unit(up_world)
    s = features["scalars"]
    gates = {
        name + "_curled": bool(s[name + "_curl"] >= config.min_finger_curl
                                and s[name + "_extension_ratio"] <= config.max_finger_extension)
        for name in FINGER_CHAINS
    }
    gates["thumb_straight"] = bool(s["thumb_angle_deg"] >= config.min_thumb_angle_deg)
    gates["thumb_away_from_palm"] = bool(s["thumb_tip_palm_distance"] >= config.min_thumb_palm_distance)
    gates["thumb_away_from_index"] = bool(s["thumb_index_tip_distance"] >= config.min_thumb_index_distance)
    q = float(np.clip(np.dot(features["thumb_direction_world"], up), -1, 1))
    label = "other"
    failed = [name for name, ok in gates.items() if not ok]
    if failed:
        reason = "shape: " + ", ".join(failed)
    elif q >= config.min_direction_cosine:
        label, reason = "thumbs_up", "shape_and_direction"
    elif q <= -config.min_direction_cosine:
        label, reason = "thumbs_down", "shape_and_direction"
    else:
        reason = "thumb_not_vertical"
    return {"raw_label": label, "reason": reason, "direction_cosine": q, "gates": gates}


@dataclass
class _State:
    frame: int
    timestamp: float
    candidate: str
    since: float


class GesturePipeline:
    """Feed one public frame record at a time, with timestamps in seconds.

    Existing tracked_hands JSON contains slot IDs, not poses. Therefore the
    adapter deliberately reads diagnostics.hands. Every frame emits both slots,
    including invalid/missing hands, so a disappearance cannot retain a label.
    """

    def __init__(self, up_world, *, coordinate_frame, config=None,
                 input_mode="geometry12", slot_handedness=None):
        self.up_world = unit(up_world)
        if not isinstance(coordinate_frame, str) or not coordinate_frame.strip():
            raise ValueError("An explicit coordinate_frame name is required")
        self.coordinate_frame = coordinate_frame
        self.config = config or ThumbConfig()
        feature_names(input_mode)  # Validate before processing any frames.
        self.input_mode = input_mode
        self.slot_handedness = dict(slot_handedness or {})
        if any(key not in ("0", "1") or value not in ("left", "right")
               for key, value in self.slot_handedness.items()):
            raise ValueError("slot_handedness must map string slots 0/1 to left/right")
        if len(set(self.slot_handedness.values())) != len(self.slot_handedness):
            raise ValueError("Two slots cannot be configured as the same hand")
        self._states = {}

    def reset(self, hand_id=None):
        """Call on a tracker restart/identity reset, even if no invalid frame occurs."""
        if hand_id is None:
            self._states.clear()
        else:
            self._states.pop(str(hand_id), None)

    def process_record(self, record, *, timestamp, timestamp_source="explicit_seconds"):
        if not isinstance(record, Mapping):
            raise ValueError("Frame record must be an object")
        frame = record.get("frame_index")
        if isinstance(frame, bool) or not isinstance(frame, Integral) or frame < 0:
            raise ValueError("frame_index must be a nonnegative integer")
        if isinstance(timestamp, bool) or not isinstance(timestamp, Real) or not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite seconds")
        diagnostics = record.get("diagnostics")
        hands = diagnostics.get("hands", {}) if isinstance(diagnostics, Mapping) else {}
        if not isinstance(hands, Mapping):
            hands = {}
        return [self._process_hand(str(h), hands.get(str(h), {}), int(frame), float(timestamp),
                                   timestamp_source, bool(record.get("error"))) for h in (0, 1)]

    def _process_hand(self, hand, item, frame, timestamp, timestamp_source, frame_error):
        item = item if isinstance(item, Mapping) else {}
        result = {
            "frame_index": frame, "timestamp_seconds": timestamp,
            "timestamp_source": timestamp_source, "hand_id": hand,
            "handedness": self.slot_handedness.get(hand),
            "handedness_source": "configured_slot_map" if hand in self.slot_handedness else "unknown",
            "coordinate_frame": self.coordinate_frame, "coordinate_units": "mm",
            "up_world": self.up_world.tolist(), "config": asdict(self.config),
            "tracked": item.get("tracked") is True,
            "lifecycle": item.get("lifecycle"), "suspect": item.get("suspect"),
            "pose_health_reason": item.get("pose_health_reason"),
            "valid": False, "raw_label": "invalid", "label": "invalid",
            "reason": "invalid_tracking", "features": None, "gates": {},
            "direction_cosine": None, "reset_reason": None, "stabilizing": False,
            "model_input": None,
        }
        invalid = None
        if frame_error:
            invalid = "frame_error"
        elif item.get("tracked") is not True:
            invalid = "not_tracked"
        elif item.get("lifecycle") != "tracking":
            invalid = "not_tracking"
        elif item.get("suspect") is not False:
            invalid = "suspect_or_missing_health"
        if invalid is None:
            try:
                result["features"] = extract_features(item.get("landmarks"))
            except (ValueError, TypeError, OverflowError) as exc:
                invalid = "invalid_geometry: " + str(exc)
        if invalid is not None:
            self.reset(hand)
            result.update(reason=invalid, reset_reason=invalid)
            return result
        result["valid"] = True
        result["model_input"] = model_input(result["features"], self.up_world, self.input_mode)
        decision = classify_features(result["features"], self.up_world, self.config)
        result.update(decision)
        previous = self._states.get(hand)
        if previous is not None:
            if frame != previous.frame + 1:
                result["reset_reason"] = "frame_discontinuity"
            elif timestamp <= previous.timestamp:
                result["reset_reason"] = "non_increasing_timestamp"
            elif timestamp - previous.timestamp > self.config.max_gap_seconds:
                result["reset_reason"] = "timestamp_gap"
            if result["reset_reason"]:
                previous = None
        raw = decision["raw_label"]
        since = previous.since if previous is not None and previous.candidate == raw else timestamp
        self._states[hand] = _State(frame, timestamp, raw, since)
        # Release immediately on a changed/other shape; never carry a stale trigger.
        result["label"] = raw if raw == "other" or timestamp - since + 1e-12 >= self.config.hold_seconds else "other"
        result["stabilizing"] = raw != "other" and result["label"] == "other"
        return result
