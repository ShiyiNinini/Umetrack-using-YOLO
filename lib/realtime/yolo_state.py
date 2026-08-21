"""Pure YOLO verification metrics and per-hand watchdog state."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from numbers import Integral, Real
from typing import Any, Mapping, Sequence
from types import MappingProxyType

import numpy as np


class HandLifecycle(str, Enum):
    ABSENT = "absent"
    DETECTING = "detecting"
    TRACKING = "tracking"
    RECOVERING = "recovering"


def _view_key_valid(key: Any) -> bool:
    return isinstance(key, Integral) and not isinstance(key, bool) and int(key) in (0, 1)


def _array(value: Any, *, ndim: int | None = None, name: str = "value") -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind in "bOUSc":
        raise ValueError(f"{name} must be numeric")
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    return arr


def axis_aligned_bbox(projected_visible_points: Any) -> tuple[float, float, float, float]:
    points = _array(projected_visible_points, ndim=2, name="projected_visible_points")
    if points.shape[1] != 2 or points.shape[0] < 2:
        raise ValueError("projected_visible_points must have shape (N, 2)")
    return (float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max()))


# Friendly aliases used by callers and tests.
bbox_from_projected_points = axis_aligned_bbox


def _box(value: Any, name: str) -> tuple[float, float, float, float]:
    arr = _array(value, name=name)
    if arr.shape == (4,):
        x1, y1, x2, y2 = map(float, arr)
        if x2 < x1 or y2 < y1:
            raise ValueError(f"{name} has inverted bounds")
        return x1, y1, x2, y2
    if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 3:
        return axis_aligned_bbox(arr)
    raise ValueError(f"{name} must be (4,) or (N,2)")


def bbox_iou(first: Any, second: Any) -> float:
    ax1, ay1, ax2, ay2 = _box(first, "first")
    bx1, by1, bx2, by2 = _box(second, "second")
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def normalized_center_distance(projected_bbox: Any, obb: Any) -> float:
    a = _box(projected_bbox, "projected_bbox")
    b = _box(obb, "obb")
    ac = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
    bc = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    diagonal = math.hypot(b[2] - b[0], b[3] - b[1])
    if diagonal <= 0:
        raise ValueError("obb must have positive diagonal")
    return float(np.linalg.norm(ac - bc) / diagonal)


def projection_outside_ratio(projected_points: Any, image_size: Sequence[float], visible: Any = None) -> float:
    points = _array(projected_points, ndim=2, name="projected_points")
    try: size_len = len(image_size)
    except TypeError as exc: raise ValueError("projected_points and image_size are malformed") from exc
    if points.shape[1] != 2 or size_len != 2:
        raise ValueError("projected_points and image_size are malformed")
    width, height = _array(image_size, ndim=1, name="image_size")
    if width <= 0 or height <= 0:
        raise ValueError("image_size must be positive")
    if visible is not None:
        mask = np.asarray(visible)
        if mask.ndim != 1 or mask.shape != (len(points),) or any(type(v) is not bool for v in mask.tolist()):
            raise ValueError("visible mask length mismatch")
        return float(np.count_nonzero(~mask) / len(mask))
    outside = (points[:, 0] < 0) | (points[:, 1] < 0) | (points[:, 0] > width - 1) | (points[:, 1] > height - 1)
    return float(np.count_nonzero(outside) / len(points))


outside_ratio = projection_outside_ratio


def wrist_jump(previous_wrist_mm: Any, current_wrist_mm: Any) -> float:
    prev = _array(previous_wrist_mm, ndim=1, name="previous_wrist_mm")
    cur = _array(current_wrist_mm, ndim=1, name="current_wrist_mm")
    if prev.shape != cur.shape or prev.size != 3:
        raise ValueError("wrist points must both have shape (3,)")
    return float(np.linalg.norm(cur - prev))


@dataclass(frozen=True)
class WatchdogMeasurement:
    matching_views: int
    min_projected_iou: float | None
    normalized_center_distance: float | None
    wrist_jump_mm: float | None
    outside_ratio: float | None
    valid: bool
    reason: str
    per_view_iou: Mapping[Any, float] = field(default_factory=dict)
    per_view_outside_ratio: Mapping[Any, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.matching_views) is not int or not 0 <= self.matching_views <= 2:
            raise ValueError("matching_views must be an integer in [0, 2]")
        for name in ("min_projected_iou", "normalized_center_distance", "wrist_jump_mm", "outside_ratio"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{name} must be finite and nonnegative")
                if name in ("min_projected_iou", "outside_ratio") and value > 1:
                    raise ValueError(f"{name} must be in [0, 1]")
                object.__setattr__(self, name, float(value))
        if not isinstance(self.valid, bool) or not isinstance(self.reason, str):
            raise ValueError("valid and reason have invalid types")
        if self.valid and self.reason != "ok":
            raise ValueError("valid measurements must have reason 'ok'")
        if not self.valid and (not self.reason or self.reason == "ok"):
            raise ValueError("invalid measurements require a non-empty reason other than 'ok'")
        for name in ("per_view_iou", "per_view_outside_ratio"):
            value = getattr(self, name)
            if not isinstance(value, Mapping) or any(not _view_key_valid(k) for k in value):
                raise ValueError(f"{name} must use view keys 0 and 1")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value.values()):
                raise ValueError(f"{name} values must be numeric non-bool")
            copied = {int(k): float(v) for k, v in value.items()}
            if any(not math.isfinite(v) or v < 0 or (name.endswith("iou") and v > 1) or (name.endswith("ratio") and v > 1) for v in copied.values()):
                raise ValueError(f"{name} values are out of range")
            object.__setattr__(self, name, MappingProxyType(copied))

    def to_jsonable(self) -> dict[str, Any]:
        measurements = {"matching_views": self.matching_views, "min_projected_iou": self.min_projected_iou,
                        "normalized_center_distance": self.normalized_center_distance,
                        "wrist_jump_mm": self.wrist_jump_mm, "outside_ratio": self.outside_ratio,
                        "per_view_iou": dict(self.per_view_iou), "per_view_outside_ratio": dict(self.per_view_outside_ratio)}
        import copy
        return {"measurements": copy.deepcopy(measurements), "raw": copy.deepcopy(measurements), "decision": {"valid": self.valid, "reason": self.reason}}

    @property
    def min_iou(self) -> float | None:
        return self.min_projected_iou

    @property
    def center_distance(self) -> float | None:
        return self.normalized_center_distance

    @property
    def matching_view_count(self) -> int:
        return self.matching_views

    @property
    def projected_iou(self) -> float | None:
        return self.min_projected_iou

    def to_json(self) -> dict[str, Any]:
        return self.to_jsonable()


@dataclass(frozen=True)
class PoseHealthMeasurement:
    valid: bool
    reason: str
    maximum_outside_ratio: float
    wrist_jump_mm: float | None
    per_view_outside_ratio: Mapping[Any, float]

    def __post_init__(self) -> None:
        if not isinstance(self.valid, bool) or not isinstance(self.reason, str):
            raise ValueError("valid and reason have invalid types")
        if self.valid and self.reason != "ok":
            raise ValueError("valid measurements must have reason 'ok'")
        if not self.valid and (not self.reason or self.reason == "ok"):
            raise ValueError("invalid measurements require a non-empty reason other than 'ok'")
        ratios = self.per_view_outside_ratio
        if not isinstance(ratios, Mapping) or any(not _view_key_valid(k) for k in ratios):
            raise ValueError("per_view_outside_ratio must use exact view keys 0 and 1")
        copied = {int(k): value for k, value in ratios.items()}
        if set(copied) != {0, 1}:
            raise ValueError("per_view_outside_ratio must use exact view keys 0 and 1")
        for value in copied.values():
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("per_view_outside_ratio values must be finite in [0, 1]")
        copied = {key: float(value) for key, value in copied.items()}
        maximum = self.maximum_outside_ratio
        if isinstance(maximum, bool) or not isinstance(maximum, Real) or not math.isfinite(maximum) or not 0 <= maximum <= 1:
            raise ValueError("maximum_outside_ratio must be finite in [0, 1]")
        if float(maximum) != max(copied.values()):
            raise ValueError("maximum_outside_ratio must equal the maximum per-view ratio")
        jump = self.wrist_jump_mm
        if jump is not None:
            if isinstance(jump, bool) or not isinstance(jump, Real) or not math.isfinite(jump) or jump < 0:
                raise ValueError("wrist_jump_mm must be finite and nonnegative")
            object.__setattr__(self, "wrist_jump_mm", float(jump))
        object.__setattr__(self, "maximum_outside_ratio", float(maximum))
        object.__setattr__(self, "per_view_outside_ratio", MappingProxyType(copied))

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reason": self.reason,
            "maximum_outside_ratio": float(self.maximum_outside_ratio),
            "wrist_jump_mm": self.wrist_jump_mm,
            "per_view_outside_ratio": dict(self.per_view_outside_ratio),
        }


def evaluate_pose_health(projected_points_by_view: Mapping[Any, Any], *, image_size: Mapping[Any, Any],
                         previous_wrist_mm: Any = None, current_wrist_mm: Any = None,
                         outside_ratio_threshold: float = .50,
                         wrist_jump_threshold_mm: float = 150.0) -> PoseHealthMeasurement:
    if not isinstance(projected_points_by_view, Mapping) or set(projected_points_by_view) != {0, 1} \
            or any(not _view_key_valid(key) for key in projected_points_by_view):
        raise ValueError("projected_points_by_view must use exact view keys 0 and 1")
    if not isinstance(image_size, Mapping) or set(image_size) != {0, 1} \
            or any(not _view_key_valid(key) for key in image_size):
        raise ValueError("image_size must use exact view keys 0 and 1")
    for name, threshold, upper in (("outside_ratio_threshold", outside_ratio_threshold, 1),
                                   ("wrist_jump_threshold_mm", wrist_jump_threshold_mm, None)):
        if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold) \
                or threshold < 0 or (upper is not None and threshold > upper):
            raise ValueError(f"{name} must be finite and sensible")
    if (previous_wrist_mm is None) != (current_wrist_mm is None):
        raise ValueError("previous_wrist_mm and current_wrist_mm must both be supplied or omitted")
    ratios = {}
    for view in (0, 1):
        size = _array(image_size[view], ndim=1, name=f"image_size[{view}]")
        if size.shape != (2,) or np.any(size <= 0):
            raise ValueError(f"image_size[{view}] must be positive width,height")
        observation = projected_points_by_view[view]
        visible = None
        if isinstance(observation, Mapping):
            visible = observation.get("visible")
            observation = observation.get("points", observation.get("projected"))
            if observation is None:
                raise ValueError(f"projected_points_by_view[{view}] missing points")
        ratios[view] = projection_outside_ratio(observation, size, visible)
    jump = None if previous_wrist_mm is None else wrist_jump(previous_wrist_mm, current_wrist_mm)
    maximum = max(ratios.values())
    if maximum > outside_ratio_threshold:
        reason = "outside_ratio_above_threshold"
    elif jump is not None and jump > wrist_jump_threshold_mm:
        reason = "wrist_jump_above_threshold"
    else:
        reason = "ok"
    return PoseHealthMeasurement(reason == "ok", reason, maximum, jump, ratios)


def evaluate_watchdog(projected_points_by_view: Mapping[Any, Any], yolo_obbs_by_view: Mapping[Any, Any],
                      *, image_size: Sequence[float] | None = None, previous_wrist_mm: Any = None,
                      current_wrist_mm: Any = None, iou_threshold: float = .2,
                      center_distance_threshold: float = .75, wrist_jump_threshold_mm: float = 150.0,
                      outside_ratio_threshold: float = .30) -> WatchdogMeasurement:
    if not isinstance(projected_points_by_view, Mapping) or not isinstance(yolo_obbs_by_view, Mapping):
        raise ValueError("view observations must be mappings")
    for name, observations in (("projected_points_by_view", projected_points_by_view), ("yolo_obbs_by_view", yolo_obbs_by_view)):
        if any(not _view_key_valid(k) for k in observations):
            raise ValueError(f"{name} must use exact view keys 0 and 1")
    for name, threshold, lo, hi in (("iou_threshold", iou_threshold, 0, 1), ("center_distance_threshold", center_distance_threshold, 0, None), ("wrist_jump_threshold_mm", wrist_jump_threshold_mm, 0, None), ("outside_ratio_threshold", outside_ratio_threshold, 0, 1)):
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < lo or (hi is not None and threshold > hi):
            raise ValueError(f"{name} must be finite and sensible")
    def unpack_projected(value, view):
        visible = None
        if isinstance(value, Mapping):
            visible = value.get("visible")
            value = value.get("points", value.get("projected"))
            if value is None: raise ValueError(f"projected[{view}] missing points")
        axis_aligned_bbox(value)
        if visible is not None:
            # validate visibility even if this view is unmatched
            projection_outside_ratio(value, (1, 1), visible)
        return value, visible
    projected_inputs = {v: unpack_projected(x, v) for v, x in projected_points_by_view.items()}
    for v, x in yolo_obbs_by_view.items(): _box(x, f"obb[{v}]")
    if image_size is not None:
        if isinstance(image_size, Mapping):
            if any(not _view_key_valid(k) for k in image_size): raise ValueError("image_size must use exact view keys 0 and 1")
            for view, size in image_size.items():
                dims = _array(size, ndim=1, name=f"image_size[{view}]")
                if dims.shape != (2,) or np.any(dims <= 0): raise ValueError(f"image_size[{view}] must be positive width,height")
            for v in set(projected_points_by_view) | set(yolo_obbs_by_view):
                if v not in image_size: raise ValueError(f"image_size missing view {v}")
        else:
            dims = _array(image_size, ndim=1, name="image_size")
            if dims.shape != (2,) or np.any(dims <= 0): raise ValueError("image_size must be positive width,height")
    matching = sorted(set(projected_points_by_view) & set(yolo_obbs_by_view))
    if len(matching) < 2:
        return WatchdogMeasurement(len(matching), None, None, None, None, False, "no_matching_views")
    ious, centers, outs = {}, {}, {}
    for view in matching:
        projected_input, visible = projected_inputs[view]
        projected = axis_aligned_bbox(projected_input)
        obb = _box(yolo_obbs_by_view[view], f"obb[{view}]")
        ious[view] = bbox_iou(projected, obb)
        centers[view] = normalized_center_distance(projected, obb)
        if image_size is None:
            outs[view] = 0.0
        else:
            size = image_size.get(view) if isinstance(image_size, Mapping) else image_size
            outs[view] = projection_outside_ratio(projected_input, size, visible)
    jump = None if previous_wrist_mm is None or current_wrist_mm is None else wrist_jump(previous_wrist_mm, current_wrist_mm)
    minimum_iou, maximum_center, maximum_outside = min(ious.values()), max(centers.values()), max(outs.values())
    checks = [(minimum_iou < iou_threshold, "iou_below_threshold"), (maximum_center > center_distance_threshold, "center_distance_above_threshold"),
              (jump is not None and jump > wrist_jump_threshold_mm, "wrist_jump_above_threshold"), (maximum_outside > outside_ratio_threshold, "outside_ratio_above_threshold")]
    failed = next((reason for bad, reason in checks if bad), None)
    return WatchdogMeasurement(len(matching), minimum_iou, maximum_center, jump, maximum_outside, failed is None, failed or "ok", ious, outs)


class YoloTrackingCoordinator:
    def __init__(self, search_interval: int = 10, verify_interval: int = 30, max_anomalies: int = 3):
        for name, value in (("search_interval", search_interval), ("verify_interval", verify_interval), ("max_anomalies", max_anomalies)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.search_interval, self.verify_interval, self.max_anomalies = search_interval, verify_interval, max_anomalies
        self.states = {0: HandLifecycle.ABSENT, 1: HandLifecycle.ABSENT}
        self.anomaly_streaks = {0: 0, 1: 0}
        self.latest = {0: None, 1: None}
        self.hand_states = self.states
        self.streaks = self.anomaly_streaks
        self.latest_measurements = self.latest
        self.latest_reasons = {0: "", 1: ""}

    def _hand(self, hand_index: int) -> int:
        if not _view_key_valid(hand_index): raise ValueError("hand_index must be exact integer 0 or 1")
        return int(hand_index)

    def should_detect(self, frame_index: int, tracked_hands: Sequence[int]) -> bool:
        if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0: raise ValueError("frame_index must be nonnegative")
        try: values = list(tracked_hands)
        except TypeError as exc: raise ValueError("tracked_hands must be an iterable of exact hand IDs") from exc
        if any(not _view_key_valid(v) for v in values): raise ValueError("tracked_hands must contain exact IDs 0 and 1")
        hands = {int(v) for v in values}
        if not hands: return True
        if len(hands) == 1:
            interval = self.search_interval
        elif any(self.states[hand] is HandLifecycle.RECOVERING for hand in hands):
            interval = self.search_interval
        else:
            interval = self.verify_interval
        return frame_index % interval == 0

    def mark_tracked(self, hand_index: int) -> None:
        h = self._hand(hand_index); self.states[h] = HandLifecycle.TRACKING; self.anomaly_streaks[h] = 0
    def mark_absent(self, hand_index: int) -> None:
        h = self._hand(hand_index); self.states[h] = HandLifecycle.ABSENT; self.anomaly_streaks[h] = 0
    def mark_detecting(self, hand_index: int) -> None:
        h = self._hand(hand_index); self.states[h] = HandLifecycle.DETECTING; self.anomaly_streaks[h] = 0
    def mark_recovering(self, hand_index: int) -> None:
        h = self._hand(hand_index); self.states[h] = HandLifecycle.RECOVERING; self.anomaly_streaks[h] = 0
    def observe(self, hand_index: int, valid: bool, reason: str = "", measurement: WatchdogMeasurement | None = None) -> set[int]:
        h = self._hand(hand_index)
        if not isinstance(valid, bool): raise ValueError("valid must be bool")
        if not isinstance(reason, str) or (valid and reason != "ok") or (not valid and (not reason or reason == "ok")):
            raise ValueError("valid and reason are incoherent")
        if measurement is not None:
            if not isinstance(measurement, WatchdogMeasurement): raise ValueError("measurement must be WatchdogMeasurement")
            if measurement.valid != valid or measurement.reason != reason: raise ValueError("measurement and observation decision disagree")
        self.latest[h] = measurement if measurement is not None else reason
        self.latest_reasons[h] = reason
        if valid:
            self.anomaly_streaks[h] = 0; self.states[h] = HandLifecycle.TRACKING; return set()
        self.anomaly_streaks[h] += 1
        if self.anomaly_streaks[h] >= self.max_anomalies:
            newly = self.states[h] != HandLifecycle.RECOVERING; self.states[h] = HandLifecycle.RECOVERING
            return {h} if newly else set()
        return set()
    def seedable_hands(self) -> set[int]: return {h for h, state in self.states.items() if state in (HandLifecycle.ABSENT, HandLifecycle.DETECTING, HandLifecycle.RECOVERING)}
    def accept_seed(self, hand_index: int) -> None: self.mark_tracked(hand_index)
    def get_state(self, hand_index: int) -> HandLifecycle: return self.states[self._hand(hand_index)]
