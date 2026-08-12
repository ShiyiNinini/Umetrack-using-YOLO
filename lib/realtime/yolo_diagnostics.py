"""Stable, JSON-native records for YOLO/pose tracking diagnostics."""
from dataclasses import dataclass, field
import json
import math
from typing import Any, Mapping, Optional
import numpy as np

SCHEMA_VERSION = 1
_RAW_RESERVED_KEYS = {
    "yolo_confidence", "association_score", "iou", "center_distance",
    "wrist_jump_mm", "outside_ratio", "matched_views",
}

def _finite(value, name):
    if value is None: return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite numeric or None")
    return float(value)

def _landmarks(value):
    if value is None: return None
    a = np.asarray(value)
    if a.shape != (21, 3) or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
        raise ValueError("landmarks_3d must be finite shape (21, 3)")
    return [[float(x) for x in row] for row in a]

@dataclass
class HandDiagnostics:
    state: str = "absent"
    roi_source: str = "none"
    num_views: int = 0
    landmarks_3d: Any = None
    yolo_confidence: Optional[float] = None
    association_score: Optional[float] = None
    iou: Optional[float] = None
    center_distance: Optional[float] = None
    wrist_jump_mm: Optional[float] = None
    outside_ratio: Optional[float] = None
    matched_views: Optional[int] = None
    anomaly_streak: int = 0
    valid: bool = False
    reason: str = "absent"
    reset_recovery_reason: Optional[str] = None
    raw_observations: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.raw_observations, Mapping):
            raise TypeError("raw_observations must be a mapping")
        for key, value in self.raw_observations.items():
            if str(key) in _RAW_RESERVED_KEYS:
                raise ValueError(f"raw_observations key {key!r} is reserved")
            _native(value)

    def to_jsonable(self):
        if self.state not in {"absent", "detecting", "tracking", "recovering"}: raise ValueError("invalid state")
        if self.roi_source not in {"yolo", "previous_pose", "none"}: raise ValueError("invalid roi_source")
        if not isinstance(self.num_views, int) or isinstance(self.num_views, bool) or self.num_views < 0: raise ValueError("num_views must be non-negative int")
        if self.matched_views is not None and (not isinstance(self.matched_views, int) or isinstance(self.matched_views, bool) or self.matched_views < 0): raise ValueError("matched_views must be non-negative int or None")
        if not isinstance(self.anomaly_streak, int) or isinstance(self.anomaly_streak, bool) or self.anomaly_streak < 0: raise ValueError("anomaly_streak must be non-negative int")
        if not isinstance(self.valid, bool) or not isinstance(self.reason, str): raise ValueError("invalid decision")
        raw = {str(k): _native(v) for k, v in dict(self.raw_observations).items()}
        return {"state": self.state, "roi_source": self.roi_source, "num_views": self.num_views,
                "landmarks_3d": _landmarks(self.landmarks_3d), "raw": {
                    "yolo_confidence": _finite(self.yolo_confidence, "yolo_confidence"),
                    "association_score": _finite(self.association_score, "association_score"),
                    "iou": _finite(self.iou, "iou"), "center_distance": _finite(self.center_distance, "center_distance"),
                    "wrist_jump_mm": _finite(self.wrist_jump_mm, "wrist_jump_mm"), "outside_ratio": _finite(self.outside_ratio, "outside_ratio"),
                    "matched_views": self.matched_views, **raw}, "anomaly_streak": self.anomaly_streak,
                "decision": {"valid": self.valid, "reason": self.reason}, "reset_recovery_reason": self.reset_recovery_reason}

@dataclass
class FrameDiagnostics:
    frame_index: int
    timestamp: Any = None
    timestamp_delta_ms: Optional[float] = None
    yolo_ran: bool = False
    timings: Mapping[str, Any] = field(default_factory=dict)
    hands: Mapping[int, HandDiagnostics] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.hands, Mapping):
            raise TypeError("hands must be a mapping")
        for key, value in self.hands.items():
            if isinstance(key, (bool, np.bool_)) or not isinstance(key, (int, np.integer)) or int(key) not in (0, 1):
                raise ValueError("hands may contain only hand IDs 0 and 1")
            if not isinstance(value, HandDiagnostics):
                raise TypeError("hands values must be HandDiagnostics")
        _native(self.timestamp)
        _native(dict(self.timings))

    def to_jsonable(self):
        if not isinstance(self.frame_index, int) or isinstance(self.frame_index, bool) or self.frame_index < 0: raise ValueError("frame_index must be non-negative int")
        if not isinstance(self.yolo_ran, bool): raise ValueError("yolo_ran must be bool")
        hands = {str(i): (self.hands.get(i, HandDiagnostics())).to_jsonable() for i in (0, 1)}
        return {"schema_version": SCHEMA_VERSION, "frame_index": self.frame_index,
                "timestamps": _native(self.timestamp), "timestamp_delta_ms": _finite(self.timestamp_delta_ms, "timestamp_delta_ms"),
                "yolo_ran": self.yolo_ran, "timings": _native(dict(self.timings)), "hands": hands}

def _native(value):
    if isinstance(value, np.generic): return _native(value.item())
    if isinstance(value, np.ndarray): return [_native(v) for v in value.tolist()]
    if isinstance(value, Mapping): return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_native(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): raise ValueError("non-finite value")
    if value is None or isinstance(value, (bool, int, str)): return value
    if isinstance(value, float): return value
    raise TypeError(f"unsupported non-JSON-native value: {type(value).__name__}")

def serialize_frame_record(record: FrameDiagnostics): return record.to_jsonable()
def frame_record_to_jsonable(record: FrameDiagnostics): return record.to_jsonable()
def dumps_frame_record(record: FrameDiagnostics): return json.dumps(record.to_jsonable(), sort_keys=True, allow_nan=False)

serialize_frame = serialize_frame_record
frame_to_jsonable = frame_record_to_jsonable
