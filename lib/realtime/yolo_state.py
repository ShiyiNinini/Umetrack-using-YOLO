"""Pure YOLO verification metrics and per-hand watchdog state."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping, Sequence

import numpy as np


class HandLifecycle(str, Enum):
    ABSENT = "absent"
    DETECTING = "detecting"
    TRACKING = "tracking"
    RECOVERING = "recovering"


def _array(value: Any, *, ndim: int | None = None, name: str = "value") -> np.ndarray:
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
    if points.shape[1] != 2 or len(image_size) != 2:
        raise ValueError("projected_points and image_size are malformed")
    width, height = _array(image_size, ndim=1, name="image_size")
    if width <= 0 or height <= 0:
        raise ValueError("image_size must be positive")
    if visible is not None:
        mask = np.asarray(visible, dtype=bool)
        if mask.shape != (len(points),):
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
        if not isinstance(self.matching_views, int) or isinstance(self.matching_views, bool) or self.matching_views < 0:
            raise ValueError("matching_views must be a nonnegative integer")
        for name in ("min_projected_iou", "normalized_center_distance", "wrist_jump_mm", "outside_ratio"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.valid, bool) or not isinstance(self.reason, str):
            raise ValueError("valid and reason have invalid types")

    def to_jsonable(self) -> dict[str, Any]:
        measurements = {"matching_views": self.matching_views, "min_projected_iou": self.min_projected_iou,
                        "normalized_center_distance": self.normalized_center_distance,
                        "wrist_jump_mm": self.wrist_jump_mm, "outside_ratio": self.outside_ratio,
                        "per_view_iou": dict(self.per_view_iou), "per_view_outside_ratio": dict(self.per_view_outside_ratio)}
        return {"measurements": measurements, "raw": measurements.copy(), "decision": {"valid": self.valid, "reason": self.reason}}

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


def evaluate_watchdog(projected_points_by_view: Mapping[Any, Any], yolo_obbs_by_view: Mapping[Any, Any],
                      *, image_size: Sequence[float] | None = None, previous_wrist_mm: Any = None,
                      current_wrist_mm: Any = None, iou_threshold: float = .2,
                      center_distance_threshold: float = .75, wrist_jump_threshold_mm: float = 150.0,
                      outside_ratio_threshold: float = .30) -> WatchdogMeasurement:
    if not isinstance(projected_points_by_view, Mapping) or not isinstance(yolo_obbs_by_view, Mapping):
        raise ValueError("view observations must be mappings")
    matching = sorted(set(projected_points_by_view) & set(yolo_obbs_by_view), key=str)
    if len(matching) < 2:
        for view in matching:
            projected_input = projected_points_by_view[view]
            if isinstance(projected_input, Mapping):
                projected_input = projected_input.get("points", projected_input.get("projected"))
            axis_aligned_bbox(projected_input)
            _box(yolo_obbs_by_view[view], f"obb[{view}]")
        return WatchdogMeasurement(len(matching), None, None, None, None, False, "no_matching_views")
    ious, centers, outs = {}, {}, {}
    for view in matching:
        projected_input = projected_points_by_view[view]
        visible = None
        if isinstance(projected_input, Mapping):
            visible = projected_input.get("visible")
            projected_input = projected_input.get("points", projected_input.get("projected"))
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
        if hand_index not in (0, 1): raise ValueError("hand_index must be 0 or 1")
        return hand_index

    def should_detect(self, frame_index: int, tracked_hands: Sequence[int]) -> bool:
        if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0: raise ValueError("frame_index must be nonnegative")
        hands = set(tracked_hands)
        if not hands <= {0, 1}: raise ValueError("tracked_hands must contain only 0 and 1")
        if not hands: return True
        if any(state in (HandLifecycle.RECOVERING, HandLifecycle.DETECTING) for state in self.states.values()): return True
        return frame_index % (self.search_interval if len(hands) == 1 else self.verify_interval) == 0

    def mark_tracked(self, hand_index: int) -> None:
        h = self._hand(hand_index); self.states[h] = HandLifecycle.TRACKING; self.anomaly_streaks[h] = 0
    def mark_absent(self, hand_index: int) -> None: self.states[self._hand(hand_index)] = HandLifecycle.ABSENT
    def mark_recovering(self, hand_index: int) -> None: self.states[self._hand(hand_index)] = HandLifecycle.RECOVERING
    def observe(self, hand_index: int, valid: bool, reason: str = "", measurement: WatchdogMeasurement | None = None) -> set[int]:
        h = self._hand(hand_index)
        if not isinstance(valid, bool): raise ValueError("valid must be bool")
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
