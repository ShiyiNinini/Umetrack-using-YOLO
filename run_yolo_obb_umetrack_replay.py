"""Deterministic offline replay for the YOLO-OBB/UmeTrack pipeline.

The runtime object is intentionally dependency-injected: ``process_frame`` can
therefore be exercised with small fakes without importing Ultralytics or a
camera device.  The command line wrapper supplies the real implementations.
"""
from __future__ import annotations

import itertools
import argparse
import json
import math
from numbers import Integral
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np
import cv2

from lib.realtime.capture import StereoVideoCapture
from lib.realtime.yolo_state import YoloTrackingCoordinator, HandLifecycle
from lib.realtime.yolo_state import evaluate_watchdog, evaluate_pose_health, PoseHealthMeasurement
from lib.realtime.yolo_obb import YoloObbDetector
from lib.realtime.yolo_bootstrap import YoloStereoBootstrap
from lib.realtime.yolo_bootstrap import associate_stereo_detections, assign_hand_identities
from lib.realtime.seed_crop_pipeline import track_frame_with_seed_crops


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_CHOICES = {
    "pipeline0": str(MODEL_DIR / "pipeline0.pt"),
    "pipeline1": str(MODEL_DIR / "pipeline1.pt"),
    "pipeline2": str(MODEL_DIR / "pipeline2.pt"),
    "best_v4": str(MODEL_DIR / "best_v4.pt"),
}
DEFAULT_MODEL = MODEL_CHOICES["pipeline2"]


def resolve_model_path(explicit: Optional[str], choice: str = "pipeline2") -> str:
    """Resolve a bundled model profile, with an explicit path taking precedence."""
    if explicit:
        return explicit
    try:
        return MODEL_CHOICES[choice]
    except KeyError:
        raise ValueError(f"unknown model choice: {choice}") from None


def _hand_id(value: Any, *, name: str = "hand index") -> int:
    """Validate and normalize one external hand identifier exactly once."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) not in (0, 1):
        raise ValueError(f"{name} must be an exact hand index 0 or 1")
    return int(value)


def _view_id(value: Any, *, name: str = "view index") -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) not in (0, 1):
        raise ValueError(f"{name} must be an exact view index 0 or 1")
    return int(value)


def _view_mapping(value: Any, *, name: str) -> dict[int, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    normalized: dict[int, Any] = {}
    for key, item in value.items():
        view = _view_id(key, name=f"{name} view index")
        if view in normalized:
            raise ValueError(f"{name} contains duplicate normalized view index")
        normalized[view] = item
    if set(normalized) != {0, 1}:
        raise ValueError(f"{name} must contain both views")
    return normalized


def _jsonable(value: Any) -> Any:
    """Convert replay records to strict JSON-native values.

    Replay diagnostics can contain NumPy scalars/arrays and integer-keyed
    mappings.  Keep this conversion at the record boundary so the JSONL
    writer never receives a NumPy value (or silently emits NaN/Infinity).
    """
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite value is not JSON serializable")
        return value
    raise TypeError(f"unsupported non-JSON-native value: {type(value).__name__}")


def _normalize_writer_frame(frame: np.ndarray) -> np.ndarray:
    """Return a VideoWriter-compatible BGR frame from rendered views."""
    if not isinstance(frame, np.ndarray):
        raise ValueError("rendered output frame must be grayscale or BGR")
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return frame
    raise ValueError("rendered output frame must be grayscale or BGR")


@dataclass
class FrameResult:
    frame_index: int
    detection_ran: bool
    tracked_hands: dict[int, Any] = field(default_factory=dict)
    seeds: dict[int, Any] = field(default_factory=dict)
    detections: Any = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    associated_obbs: dict[int, Any] = field(default_factory=dict)

    def to_jsonable(self) -> dict[str, Any]:
        associated = {
            int(hand): {int(view): getattr(det, "corners", det) for view, det in per_hand.items()}
            if isinstance(per_hand, Mapping) else per_hand
            for hand, per_hand in self.associated_obbs.items()
        }
        return _jsonable({"frame_index": self.frame_index, "detection_ran": self.detection_ran,
                          "tracked_hands": sorted(self.tracked_hands), "seeded_hands": sorted(self.seeds),
                          "associated_obbs": associated,
                          "error": self.error, "diagnostics": self.diagnostics})

FrameDiagnostics = FrameResult


_PUBLIC_LIFECYCLES = {"absent", "detecting", "tracking", "recovering"}


def _diagnostic_lifecycle(coordinator: Any, hand: int) -> str:
    """Return a strict public lifecycle value from real or narrow fake coordinators."""
    getter = getattr(coordinator, "get_state", None)
    if getter is None:
        return "absent"
    try:
        state = getter(int(hand))
    except Exception as exc:
        raise ValueError(f"coordinator lifecycle for hand {hand} is malformed") from exc
    try:
        value = getattr(state, "value", state)
    except Exception as exc:
        raise ValueError(f"coordinator lifecycle for hand {hand} is malformed") from exc
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception as exc:
            raise ValueError(f"coordinator lifecycle for hand {hand} is malformed") from exc
    value = value.strip().lower()
    if value.startswith("handlifecycle."):
        value = value.split(".", 1)[1]
    if value not in _PUBLIC_LIFECYCLES:
        raise ValueError(f"coordinator lifecycle for hand {hand} is unsupported")
    return value


def _diagnostic_streak(coordinator: Any, hand: int) -> int:
    """Read a coordinator streak without leaking NumPy/bool or accepting junk."""
    values = getattr(coordinator, "anomaly_streaks", None)
    if values is None:
        values = getattr(coordinator, "streaks", None)
    if values is None:
        return 0  # Compatibility default for narrow legacy fakes.
    try:
        value = values.get(int(hand), 0)
    except Exception as exc:
        raise ValueError(f"coordinator anomaly streak for hand {hand} is malformed") from exc
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"coordinator anomaly streak for hand {hand} is malformed")
    value = int(value)
    if value < 0:
        raise ValueError(f"coordinator anomaly streak for hand {hand} is malformed")
    return value


def _preflight_coordinator_diagnostics(coordinator: Any) -> dict[int, dict[str, Any]]:
    """Validate coordinator public diagnostics before any frame mutation."""
    return {hand: {"lifecycle": _diagnostic_lifecycle(coordinator, hand),
                   "anomaly_streak": _diagnostic_streak(coordinator, hand)}
            for hand in (0, 1)}


def _public_hand_diagnostics(runtime: "ReplayRuntime", display_poses: Mapping[int, Any],
                             decisions: Mapping[int, Any], pose_health: Mapping[int, Any],
                             early_status: Mapping[int, str],
                             diagnostic_state: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Construct the stable two-hand public diagnostic schema."""
    hands: dict[str, Any] = {}
    for hand in (0, 1):
        displayable = hand in display_poses
        health = "ok" if early_status.get(hand) == "accepted" else str(
            getattr(pose_health.get(hand), "reason", None)
            or runtime.pose_health_reasons.get(hand, "not_evaluated")
        )
        item: dict[str, Any] = {
            "tracked": bool(displayable),
            "landmarks": ((runtime.projection_observations.get(hand) or {}).get("landmarks").tolist()
                          if displayable and hand in runtime.projection_observations
                          and (runtime.projection_observations.get(hand) or {}).get("landmarks") is not None else None),
            "raw": ((runtime.projection_observations.get(hand) or {}).get("projected")
                    if displayable else None),
            "decision": decisions.get(hand),
            "pose_health_reason": health,
            "lifecycle": diagnostic_state[hand]["lifecycle"],
            "anomaly_streak": diagnostic_state[hand]["anomaly_streak"],
            "suspect": bool(hand in runtime.suspect_hands),
        }
        hands[str(hand)] = item
    return hands


@dataclass
class ReplayRuntime:
    detector: Any
    bootstrap: Any
    coordinator: Any
    tracker: Any
    hand_model: Any
    calibration: Any
    input_frame_factory: Callable[[Any, Any], Any]
    camera_angles: tuple[float, float] = (0.0, 0.0)
    min_num_crops: int = 2
    previous_poses: dict[int, Any] = field(default_factory=dict)
    displayable_hands: set[int] = field(default_factory=set)
    previous_landmarks: dict[int, Any] = field(default_factory=dict)
    frame_results: list[FrameResult] = field(default_factory=list)
    watchdog_fn: Callable[[Any, Any, Any], Any] | None = None
    pose_validator: Callable[[Any, Any], Any] | None = None
    projection_observations: dict[int, Any] = field(default_factory=dict)
    max_depth_consistency_mm: float = 100.0
    suspect_hands: set[int] = field(default_factory=set)
    force_detect_hands: set[int] = field(default_factory=set)
    pose_health_reasons: dict[int, str] = field(default_factory=dict)
    early_seed_status: dict[int, str] = field(default_factory=dict)
    pose_health_fn: Callable[[int, Any, Any, Any], PoseHealthMeasurement] | None = None


def _wrist_point_mm(pose: Any) -> np.ndarray:
    """Extract a finite wrist point without inventing a fallback value."""
    transform = getattr(pose, "wrist_xform", None)
    if transform is not None:
        try:
            matrix = np.asarray(transform, dtype=float)
        except (TypeError, ValueError):
            matrix = None
        if matrix is not None and matrix.shape == (4, 4) and np.all(np.isfinite(matrix)):
            point = matrix[:3, 3].copy()
            point.setflags(write=False)
            return point
    landmarks = getattr(pose, "landmarks", None)
    try:
        points = np.asarray(landmarks, dtype=float)
    except (TypeError, ValueError):
        points = np.empty((0,))
    if points.shape == (21, 3) and np.all(np.isfinite(points)):
        point = points[0].copy()
        point.setflags(write=False)
        return point
    raise ValueError("pose must provide finite wrist_xform or (21, 3) landmarks")


def _valid_seed(seed: Any) -> bool:
    crops = getattr(seed, "crop_cameras", seed)
    try:
        _view_mapping(crops, name="seed crop cameras")
    except ValueError:
        return False
    return True


def _validate_seed_payload(seed: Any) -> None:
    crops = _view_mapping(getattr(seed, "crop_cameras", seed), name="seed crop cameras")
    detections = _view_mapping(getattr(seed, "detections", None), name="seed detections")
    for detection in detections.values():
        corners = np.asarray(getattr(detection, "corners", detection))
        if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
            raise ValueError("seed OBB corners must be finite (4, 2)")
    for name in ("landmarks", "pose"):
        value = getattr(seed, name, None)
        if value is not None:
            arr = np.asarray(value)
            if arr.shape != (21, 3) or not np.all(np.isfinite(arr)):
                raise ValueError("seed landmarks must be finite with shape (21, 3)")


def _validate_tracking(result: Any) -> None:
    poses = getattr(result, "hand_poses", result if isinstance(result, Mapping) else {})
    if not isinstance(poses, Mapping):
        raise ValueError("tracker result must contain hand_poses mapping")
    for hand, pose in poses.items():
        _hand_id(hand, name="tracker hand index")
        for name in ("pose", "landmarks", "joints"):
            value = getattr(pose, name, None)
            if value is not None:
                arr = np.asarray(value)
                if name != "pose" and arr.shape != (21, 3):
                    raise ValueError("tracked landmarks must have shape (21, 3)")
                if not np.all(np.isfinite(arr)):
                    raise ValueError("tracked pose/landmarks must be finite")
        for name in ("joint_angles", "wrist_xform"):
            value = getattr(pose, name, None)
            if value is not None and not np.all(np.isfinite(np.asarray(value, dtype=float))):
                raise ValueError("tracked pose/landmarks must be finite")


def _landmarks_for_pose(hand_model: Any, pose: Any, hand: int) -> np.ndarray | None:
    """Return the canonical 21x3 world landmarks for a UmeTrack pose."""
    if pose is None or not hasattr(pose, "joint_angles") or not hasattr(pose, "wrist_xform"):
        value = getattr(pose, "landmarks", None)
        if value is None:
            return None
        arr = np.asarray(value, dtype=float)
    else:
        from lib.tracker.perspective_crop import landmarks_from_hand_pose
        arr = np.asarray(landmarks_from_hand_pose(hand_model, pose, int(hand)), dtype=float)
    if arr.shape != (21, 3) or not np.all(np.isfinite(arr)):
        raise ValueError("tracked landmarks must have finite shape (21, 3)")
    return arr


def _build_projection_observations(runtime: ReplayRuntime, poses: Mapping[int, Any], detections: Any,
                                   stereo_frame: Any) -> dict[int, Any]:
    cameras = getattr(runtime.calibration, "cameras", None)
    if cameras is None or len(cameras) != 2:
        return {}
    result: dict[int, Any] = {}
    for hand, pose in poses.items():
        landmarks = _landmarks_for_pose(runtime.hand_model, pose, int(hand))
        if landmarks is None:
            continue
        projected: dict[int, Any] = {}
        depths: dict[int, float] = {}
        for view, camera in enumerate(cameras):
            eye = np.asarray(camera.world_to_eye(landmarks), dtype=float)
            pixels = np.asarray(camera.eye_to_window(eye), dtype=float)
            if eye.shape != (21, 3) or pixels.shape != (21, 2) or not np.all(np.isfinite(eye)) or not np.all(np.isfinite(pixels)):
                raise ValueError("non-finite landmark projection")
            visible = (eye[:, 2] > 0) & (pixels[:, 0] >= 0) & (pixels[:, 0] < camera.width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < camera.height)
            projected[view] = {"points": pixels, "visible": visible.tolist()}
            depths[view] = float(np.median(eye[:, 2]))
        obbs: dict[int, Any] = {}
        if isinstance(detections, Mapping):
            # ``detections`` is keyed by hand first, then by camera view.  If
            # this hand was not associated in the current YOLO frame, do not
            # reinterpret another hand's outer key (0/1) as a view index.
            per_hand = detections.get(hand, {})
            per_hand = getattr(per_hand, "detections", per_hand)
            if isinstance(per_hand, Mapping):
                for view, det in per_hand.items():
                    obbs[int(view)] = getattr(det, "corners", det)
        result[int(hand)] = {"landmarks": landmarks, "projected": projected, "obbs": obbs,
                             "depth": depths, "depth_consistency": abs(depths[0] - depths[1])}
    return result


def _associate_current_obbs(runtime: ReplayRuntime, detections: Any, previous: Mapping[int, Any]) -> dict[int, Any]:
    cameras = getattr(runtime.calibration, "cameras", None)
    if cameras is None or not isinstance(detections, (list, tuple)) or len(detections) != 2:
        return {}
    pairs = associate_stereo_detections(cameras, detections)
    return {int(hand): {0: pair.left, 1: pair.right} for hand, pair in assign_hand_identities(pairs, previous)}


def _preflight_pose_health(runtime: ReplayRuntime, previous: Mapping[int, Any],
                           poses: Mapping[int, Any], observations: Mapping[int, Any],
                           stereo_frame: Any) -> dict[int, PoseHealthMeasurement]:
    """Evaluate health locally; callers commit the resulting state later."""
    decisions: dict[int, PoseHealthMeasurement] = {}
    for hand in sorted(set(previous) - set(poses)):
        if hand not in (0, 1):
            raise ValueError("pose health hand index must be 0 or 1")
        decisions[int(hand)] = PoseHealthMeasurement(
            False, "tracker_output_missing", 0.0, None, {0: 0.0, 1: 0.0}
        )
    # Some unit-level replay fakes intentionally omit calibrated cameras. In
    # that mode there is no projection to evaluate; real stereo frames always
    # have both views and are checked strictly below.
    cameras = getattr(runtime.calibration, "cameras", None)
    if cameras is None or len(cameras) != 2:
        return decisions
    sizes = {0: (stereo_frame.left.shape[1], stereo_frame.left.shape[0]),
             1: (stereo_frame.right.shape[1], stereo_frame.right.shape[0])}
    for hand in sorted(set(previous) & set(poses)):
        if hand not in (0, 1):
            raise ValueError("pose health hand index must be 0 or 1")
        observation = observations.get(hand)
        if not isinstance(observation, Mapping) or not isinstance(observation.get("projected"), Mapping) \
                or set(observation["projected"]) != {0, 1}:
            raise ValueError(f"hand {hand} missing pose-health projections")
        if runtime.pose_health_fn is None:
            measurement = evaluate_pose_health(
                observation["projected"], image_size=sizes,
                previous_wrist_mm=_wrist_point_mm(previous[hand]),
                current_wrist_mm=_wrist_point_mm(poses[hand]),
            )
        else:
            measurement = runtime.pose_health_fn(hand, previous[hand], poses[hand], observation)
        if not isinstance(measurement, PoseHealthMeasurement):
            raise ValueError("pose_health_fn must return PoseHealthMeasurement")
        decisions[int(hand)] = measurement
    return decisions


def process_frame(runtime: ReplayRuntime, frame_index: int, stereo_frame: Any) -> FrameResult:
    """Process exactly one frame, with one optional YOLO and one track call."""
    if frame_index < 0:
        raise ValueError("frame_index must be nonnegative")
    cameras = getattr(runtime.calibration, "cameras", None)
    if cameras is not None:
        if len(cameras) != 2:
            raise ValueError("stereo calibration must contain exactly two cameras")
        for view, image in zip(cameras, (stereo_frame.left, stereo_frame.right)):
            for attr, actual in (("width", image.shape[1]), ("height", image.shape[0])):
                expected = getattr(view, attr, actual)
                if int(expected) != int(actual):
                    raise ValueError(f"calibration {attr} {expected} does not match frame {actual}")
    input_frame = runtime.input_frame_factory(stereo_frame, runtime.calibration)
    # Coordinator diagnostics are an externally visible strictness boundary.
    # Reject malformed static payloads before detector/tracker/coordinator state
    # transitions so a failed frame remains fully atomic.
    diagnostic_state = _preflight_coordinator_diagnostics(runtime.coordinator)
    previous = dict(runtime.previous_poses)
    suspect_at_frame_start = {_hand_id(hand, name="suspect_hands hand index")
                              for hand in runtime.suspect_hands}
    tracked_ids = sorted(set(previous) & set(runtime.displayable_hands))
    forced_detection_hands = {_hand_id(hand, name="force_detect_hands hand index")
                              for hand in runtime.force_detect_hands}
    run_yolo = bool(forced_detection_hands) or bool(runtime.coordinator.should_detect(frame_index, tracked_ids))
    detections = []
    seeds: dict[int, Any] = {}
    bootstrap_failures: dict[str, Any] = {}
    bootstrap_previous = {h: pose for h, pose in previous.items()
                          if h not in suspect_at_frame_start}
    early_attempts: set[int] = set()
    early_reset_hands: set[int] = set()
    early_status: dict[int, str] = {}
    current_obbs: dict[int, Any] = {}
    if run_yolo:
        # A forced request is a scheduler token: consume it when the detector
        # attempt begins, even if detection or later frame processing fails.
        if forced_detection_hands:
            runtime.force_detect_hands.difference_update(forced_detection_hands)
        detections = runtime.detector.detect([stereo_frame.left, stereo_frame.right])
        raw_seeds = runtime.bootstrap.seed(input_frame, detections, bootstrap_previous)
        if not isinstance(raw_seeds, Mapping):
            raise ValueError("bootstrap seeds must be a mapping")
        bootstrap_failures = _jsonable(getattr(runtime.bootstrap, "last_failures", {}))
        allowed = {h for h in runtime.coordinator.seedable_hands()
                   if diagnostic_state[_hand_id(h, name="seedable hand index")]["lifecycle"]
                   in ("absent", "recovering")}
        lifecycle_allowed = {_hand_id(hand, name="seedable hand index") for hand in allowed}
        allowed = lifecycle_allowed | suspect_at_frame_start
        seeds = {}
        for key, value in raw_seeds.items():
            hand = _hand_id(key, name="bootstrap hand index")
            if hand in allowed:
                _validate_seed_payload(value)
                seeds[hand] = value
        early_attempts = {hand for hand in seeds if hand in suspect_at_frame_start
                          and hand not in lifecycle_allowed}
        early_status = {int(hand): "unavailable" for hand in sorted(suspect_at_frame_start)}
        # Association is detector-derived input and must be checked before an
        # early history reset or tracker inference can mutate anything else.
        current_obbs = _associate_current_obbs(runtime, detections, bootstrap_previous)
        if not isinstance(current_obbs, Mapping):
            raise ValueError("current OBB association must be a mapping")
        for hand, association in current_obbs.items():
            _hand_id(hand, name="current OBB hand index")
            if int(hand) not in (0, 1):
                raise ValueError("current OBB association returned invalid hand index")
            association = _view_mapping(association, name=f"hand {hand} stereo association")
            current_obbs[int(hand)] = association
            for detection in association.values():
                corners = np.asarray(getattr(detection, "corners", detection))
                if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
                    raise ValueError("current OBB association corners must be finite (4, 2)")
        # Reset only a suspect hand's temporal history, after all seed payloads
        # have been validated and immediately before the single tracker call.
        # Seed acceptance is deferred until the first stereo projection passes
        # the watchdog below; a detector crop can be structurally valid but
        # still geometrically inconsistent with the UmeTrack output.
    if run_yolo and early_attempts:
        early_status.update({int(hand): "attempted" for hand in sorted(early_attempts)})
        if hasattr(runtime.tracker, "reset_history"):
            for hand in sorted(early_attempts):
                runtime.tracker.reset_history([int(hand)])
                early_reset_hands.add(int(hand))
    try:
        result = track_frame_with_seed_crops(
            runtime.tracker, input_frame, runtime.hand_model, previous, seeds,
            runtime.camera_angles, min_num_crops=runtime.min_num_crops,
        )
        _validate_tracking(result)
        if runtime.pose_validator is not None:
            runtime.pose_validator(result, input_frame)
    except Exception as exc:
        fr = FrameResult(frame_index, run_yolo, {}, seeds, detections,
                         {"bootstrap_failures": bootstrap_failures,
                          "forced_detection_hands": sorted(forced_detection_hands),
                          # Frame-local status is diagnostic-only on failure;
                          # runtime.early_seed_status remains last committed.
                          "early_seed_status": {str(h): status for h, status in early_status.items()},
                          "hands": {str(h): {"tracked": False, "landmarks": None, "raw": None,
                                              "decision": None, "pose_health_reason": "not_evaluated",
                                              "lifecycle": diagnostic_state[h]["lifecycle"],
                                              "anomaly_streak": diagnostic_state[h]["anomaly_streak"],
                                              "suspect": bool(h in runtime.suspect_hands)} for h in (0, 1)}}, str(exc))
        runtime.frame_results.append(fr)
        raise
    raw_poses = getattr(result, "hand_poses", result if isinstance(result, Mapping) else {})
    poses = {}
    for key, pose in raw_poses.items():
        hand = _hand_id(key, name="tracker hand index")
        if hand in poses:
            raise ValueError("tracker returned duplicate normalized hand index")
        poses[hand] = pose
    # A tracker disappearance is a hard loss.  An anomalous pose, by contrast,
    # remains internal during the coordinator's short recovery grace period.
    lost = set(previous) - set(poses)
    used_association = bool(current_obbs)
    projection_observations = _build_projection_observations(runtime, poses, current_obbs, stereo_frame)
    for hand, observation in projection_observations.items():
        consistency = observation.get("depth_consistency")
        if not np.isfinite(consistency) or consistency > runtime.max_depth_consistency_mm:
            raise ValueError(f"hand {hand} depth consistency exceeds threshold")
    pose_health = _preflight_pose_health(runtime, previous, poses, projection_observations, stereo_frame)
    seed_candidates = dict(seeds)
    watchdog_cache = {}
    suppressed_recovering: set[int] = set()
    if run_yolo:
        for hand in poses:
            if hand in seed_candidates:
                continue
            association = current_obbs.get(int(hand))
            if association is not None and (not isinstance(association, Mapping) or set(association) != {0, 1}):
                raise ValueError(f"hand {hand} stereo association must contain views 0 and 1")
            if runtime.watchdog_fn is not None:
                value = runtime.watchdog_fn(detections, projection_observations.get(int(hand)), stereo_frame)
                if not isinstance(value, tuple) or len(value) != 2:
                    raise ValueError("watchdog decision must be (bool, reason)")
                valid, reason = value
                if not isinstance(valid, bool) or not isinstance(reason, str) or (valid and reason != "ok") or (not valid and (not reason or reason == "ok")):
                    raise ValueError("watchdog decision is incoherent")
                watchdog_cache[int(hand)] = (valid, reason)
    seed_decisions: dict[int, dict[str, Any]] = {}
    rejected_seeds: set[int] = set()
    if seed_candidates:
        missing = set(seed_candidates) - set(projection_observations)
        if missing:
            raise ValueError(f"seeded hands missing projection observations: {sorted(missing)}")
        sizes = {0: (stereo_frame.left.shape[1], stereo_frame.left.shape[0]), 1: (stereo_frame.right.shape[1], stereo_frame.right.shape[0])}
        for hand in seed_candidates:
            observation = projection_observations[hand]
            _view_mapping(observation.get("obbs", {}), name=f"seeded hand {hand} stereo OBB observations")
            if not used_association:
                raise ValueError(f"seeded hand {hand} missing stereo OBB association")
            association = current_obbs.get(hand)
            seed_detections = getattr(seed_candidates[hand], "detections", None)
            owns_association = isinstance(association, Mapping) and isinstance(seed_detections, Mapping) \
                and set(seed_detections) == {0, 1}
            if owns_association:
                for view in (0, 1):
                    expected = np.asarray(getattr(seed_detections[view], "corners", seed_detections[view]), dtype=float)
                    actual = np.asarray(getattr(association[view], "corners", association[view]), dtype=float)
                    if expected.shape != (4, 2) or actual.shape != (4, 2) or not np.allclose(expected, actual):
                        owns_association = False
                        break
            if not owns_association:
                rejected_seeds.add(int(hand))
                seed_decisions[int(hand)] = {"valid": False, "reason": "identity_mismatch"}
                continue
            measurement = evaluate_watchdog(observation["projected"], observation["obbs"], image_size=sizes)
            if not measurement.valid:
                rejected_seeds.add(int(hand))
                seed_decisions[int(hand)] = {"valid": False, "reason": str(measurement.reason)}
            else:
                seed_decisions[int(hand)] = {"valid": True, "reason": "ok"}
        seeds = {hand: value for hand, value in seed_candidates.items() if hand not in rejected_seeds}
        early_status.update({
            int(hand): "rejected" if hand in rejected_seeds else "accepted"
            for hand in sorted(early_attempts)
        })
        for hand in seeds:
            if hasattr(runtime.coordinator, "observe"):
                runtime.coordinator.observe(int(hand), True, "ok")
            runtime.coordinator.accept_seed(hand)
            diagnostic_state[int(hand)] = {"lifecycle": "tracking", "anomaly_streak": 0}
            runtime.displayable_hands.add(int(hand))
        if rejected_seeds:
            for hand in rejected_seeds:
                if hasattr(runtime.coordinator, "observe"):
                    runtime.coordinator.observe(int(hand), False, str(seed_decisions[int(hand)]["reason"]))
                poses.pop(hand, None)
                runtime.displayable_hands.discard(int(hand))
                projection_observations.pop(hand, None)
                runtime.projection_observations.pop(hand, None)
                if hasattr(runtime.tracker, "reset_history"):
                    if int(hand) not in early_reset_hands:
                        runtime.tracker.reset_history([int(hand)])
                if hasattr(runtime.coordinator, "mark_recovering"):
                    runtime.coordinator.mark_recovering(int(hand))
                diagnostic_state[int(hand)] = {"lifecycle": "recovering", "anomaly_streak": 0}
    for hand, measurement in pose_health.items():
        runtime.pose_health_reasons[int(hand)] = measurement.reason
    decisions: dict[int, dict[str, Any]] = dict(seed_decisions)
    purge: set[int] = set()
    for hand in list(poses):
        # Watchdog observations are meaningful only on detector verification
        # frames; tracking-only frames must not advance anomaly streaks.
        if run_yolo:
            if int(hand) in seed_decisions:
                decision = seed_decisions[int(hand)]
                valid, reason = bool(decision["valid"]), str(decision["reason"])
            else:
                association = current_obbs.get(int(hand))
                if association is not None and (not isinstance(association, Mapping) or set(association) != {0, 1}):
                    raise ValueError(f"hand {hand} stereo association must contain views 0 and 1")
                # A detector verification is never valid without this hand's
                # own accepted stereo pair, regardless of a custom watchdog.
                missing_association = not isinstance(association, Mapping) or set(association) != {0, 1}
                if runtime.watchdog_fn is not None:
                    valid, reason = watchdog_cache[int(hand)]
                    if missing_association:
                        valid, reason = False, "missing_projection_observations"
                    decisions[int(hand)] = {"valid": valid, "reason": reason}
                elif missing_association:
                    valid, reason = False, "missing_projection_observations"
                    decisions[int(hand)] = {"valid": False, "reason": reason}
                else:
                    valid, reason = True, "ok"
                    decisions[int(hand)] = {"valid": True, "reason": "ok"}
            if valid:
                runtime.displayable_hands.add(int(hand))
            else:
                # Hide immediately, but retain the internal pose until the
                # coordinator reports that this hand has entered recovery.
                runtime.displayable_hands.discard(int(hand))
            newly_recovering = set()
            if hasattr(runtime.coordinator, "observe") and int(hand) not in seed_decisions:
                newly_recovering = runtime.coordinator.observe(
                    int(hand), valid, "ok" if valid else reason
                ) or set()
            if int(hand) in newly_recovering:
                diagnostic_state[int(hand)] = {
                    "lifecycle": "recovering",
                    "anomaly_streak": diagnostic_state[int(hand)]["anomaly_streak"] + 1,
                }
                purge.add(int(hand))
            elif not valid:
                diagnostic_state[int(hand)]["anomaly_streak"] += 1
                if diagnostic_state[int(hand)]["anomaly_streak"] >= int(getattr(runtime.coordinator, "max_anomalies", 10**9)):
                    diagnostic_state[int(hand)]["lifecycle"] = "recovering"
                if diagnostic_state[int(hand)]["lifecycle"] == "recovering":
                # Once recovery has started, stale tracker output must not
                # repopulate the internal pose on later detector frames.
                    purge.add(int(hand))
            elif valid:
                diagnostic_state[int(hand)] = {"lifecycle": "tracking", "anomaly_streak": 0}
        else:
            state = diagnostic_state[int(hand)]["lifecycle"]
            if state == "recovering":
                # A tracking-only frame must not resurrect stale output after
                # this hand has already entered recovery.
                suppressed_recovering.add(int(hand))
                poses.pop(int(hand), None)
                projection_observations.pop(int(hand), None)
                runtime.displayable_hands.discard(int(hand))
                continue
            if state in ("absent", "detecting"):
                runtime.coordinator.mark_tracked(int(hand))
                diagnostic_state[int(hand)] = {"lifecycle": "tracking", "anomaly_streak": 0}
            if int(hand) in runtime.displayable_hands:
                continue
            # A pose hidden on a detector frame must not reappear merely
            # because tracking continued on an intervening frame.

    # Pose-health anomalies hide only their own hand. A detector verification
    # that is accepted in the same frame resolves a newly discovered suspect;
    # otherwise a new suspect gets exactly one tracking-only-frame force.
    for hand, measurement in pose_health.items():
        hand = int(hand)
        if measurement.valid:
            if run_yolo and decisions.get(hand, {}).get("valid") is True:
                runtime.suspect_hands.discard(hand)
                runtime.force_detect_hands.discard(hand)
            continue
        if run_yolo and decisions.get(hand, {}).get("valid") is True:
            runtime.suspect_hands.discard(hand)
            runtime.force_detect_hands.discard(hand)
            continue
        runtime.displayable_hands.discard(hand)
        if hand not in runtime.suspect_hands:
            runtime.suspect_hands.add(hand)
            if not run_yolo or measurement.reason == "tracker_output_missing":
                runtime.force_detect_hands.add(hand)

    for hand in purge:
        poses.pop(hand, None)
        runtime.displayable_hands.discard(hand)
        projection_observations.pop(hand, None)
        runtime.projection_observations.pop(hand, None)
        if hasattr(runtime.tracker, "reset_history"):
            if hand not in early_reset_hands and hand in previous:
                runtime.tracker.reset_history([hand])
    if lost:
        if hasattr(runtime.tracker, "reset_history"):
            runtime.tracker.reset_history(sorted(lost))
        for hand in lost:
            runtime.displayable_hands.discard(int(hand))
            if hasattr(runtime.coordinator, "mark_absent"):
                runtime.coordinator.mark_absent(int(hand))
            diagnostic_state[int(hand)] = {"lifecycle": "absent", "anomaly_streak": 0}
    runtime.projection_observations = projection_observations
    runtime.previous_poses = poses
    for hand in suppressed_recovering:
        runtime.pose_health_reasons.pop(int(hand), None)
    if run_yolo:
        # These are frame-local outcomes.  In particular, an accepted hand has
        # already been removed from suspect_hands, so status construction must
        # use the frame-start snapshot rather than the mutated runtime set.
        for hand in sorted(early_attempts - rejected_seeds):
            runtime.pose_health_reasons.pop(int(hand), None)
        for hand in sorted(suspect_at_frame_start - early_attempts):
            # Tracking output alone is only an internal grace pose while a
            # suspect waits for its scheduled detector verification.
            if decisions.get(int(hand), {}).get("valid") is not True:
                runtime.displayable_hands.discard(int(hand))
    runtime.early_seed_status = dict(early_status) if run_yolo else {}
    display_poses = {h: pose for h, pose in poses.items() if h in runtime.displayable_hands}
    display_seeds = {h: seed for h, seed in seeds.items() if h in runtime.displayable_hands}
    associated_obbs = {h: value for h, value in current_obbs.items() if h in runtime.displayable_hands}
    hands = _public_hand_diagnostics(runtime, display_poses, decisions, pose_health, early_status, diagnostic_state)
    fr = FrameResult(frame_index, run_yolo, display_poses, display_seeds, detections,
                     {"bootstrap_failures": bootstrap_failures,
                      "forced_detection_hands": sorted(forced_detection_hands),
                      "early_seed_status": {str(h): status for h, status in runtime.early_seed_status.items()},
                      "pose_health": {str(h): measurement.to_jsonable()
                                      for h, measurement in pose_health.items()},
                      "hands": hands})
    fr.associated_obbs = associated_obbs
    runtime.frame_results.append(fr)
    return fr


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left-video", required=True)
    p.add_argument("--right-video", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--model", default=None, help="YOLO OBB model path (overrides --model-choice)")
    p.add_argument("--model-choice", choices=tuple(MODEL_CHOICES), default="pipeline2",
                   help="bundled model profile (default: pipeline2)")
    p.add_argument("--output", required=True)
    p.add_argument("--json-output", required=True)
    p.add_argument("--show-yolo-boxes", action="store_true",
                   help="draw YOLO OBBs in the replay video (debug overlay; disabled by default)")
    p.add_argument("--min-num-crops", type=int, default=2)
    p.add_argument("--search-interval", type=int, default=10)
    p.add_argument("--verify-interval", type=int, default=30)
    p.add_argument("--anomalies", type=int, default=3)
    p.add_argument("--margin", type=float, default=1.4)
    p.add_argument("--max-frames", type=_positive_int, default=None,
                   help="stop after this many successfully read frames (default: full stream)")
    return p


def _positive_int(value: Any) -> int:
    """argparse converter for strictly positive, non-boolean integers."""
    if isinstance(value, bool):
        raise argparse.ArgumentTypeError("must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    # Reject values such as 1.5 passed directly, while allowing normal CLI
    # integer strings (including signs and leading zeroes).
    if isinstance(value, float) and not value.is_integer():
        raise argparse.ArgumentTypeError("must be a positive integer")
    if isinstance(value, str):
        digits = value.strip()
        if not digits.lstrip("+-").isdigit():
            raise argparse.ArgumentTypeError("must be a positive integer")
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.model = resolve_model_path(args.model, args.model_choice)
    for path, label in ((args.left_video, "left video"), (args.right_video, "right video"),
                        (args.calibration, "calibration"), (args.model, "model")):
        if not Path(path).is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    inputs = {Path(args.left_video).resolve(), Path(args.right_video).resolve(), Path(args.calibration).resolve(), Path(args.model).resolve()}
    outputs = [Path(args.output).resolve(), Path(args.json_output).resolve()]
    if len(set(outputs)) != 2 or any(p in inputs for p in outputs):
        raise ValueError("output paths must be distinct from each other and all inputs")
    for destination in outputs:
        if not destination.parent.exists():
            raise FileNotFoundError(f"output directory does not exist: {destination.parent}")
        if destination.exists() and not destination.is_file():
            raise ValueError(f"output path is not a regular file: {destination}")
    if args.min_num_crops <= 0:
        raise ValueError("--min-num-crops must be positive")
    from lib.realtime.calibration import load_stereo_calibration
    from run_realtime_stereo import input_frame_from_stereo, load_generic_hand_model
    from lib.models.model_loader import load_pretrained_model
    from lib.tracker.tracker import HandTracker, HandTrackerOpts

    calibration = load_stereo_calibration(args.calibration)
    root = str(Path(__file__).parent)
    hand_model = load_generic_hand_model(root)
    pose_model_path = str(Path(root) / "pretrained_models" / "pretrained_weights.torch")
    tracker = HandTracker(load_pretrained_model(pose_model_path), HandTrackerOpts())
    detector = YoloObbDetector(args.model)
    bootstrap = YoloStereoBootstrap(margin=args.margin, output_size=tuple(map(int, tracker._input_size)))
    def watchdog(detections, observation, frame):
        if not observation or not observation.get("projected") or not observation.get("obbs"):
            return False, "missing_projection_observations"
        sizes = {0: (frame.left.shape[1], frame.left.shape[0]), 1: (frame.right.shape[1], frame.right.shape[0])}
        measurement = evaluate_watchdog(observation["projected"], observation["obbs"], image_size=sizes)
        return measurement.valid, measurement.reason
    runtime = ReplayRuntime(
        detector, bootstrap,
        YoloTrackingCoordinator(args.search_interval, args.verify_interval, args.anomalies),
        tracker, hand_model, calibration,
        input_frame_from_stereo, tuple(calibration.camera_angles), args.min_num_crops,
    )
    runtime.watchdog_fn = watchdog
    capture = writer = records = None
    try:
        capture = StereoVideoCapture(args.left_video, args.right_video)
        records = Path(args.json_output).open("w", encoding="utf-8")
        frame_iter = capture.frames()
        if args.max_frames is not None:
            frame_iter = itertools.islice(frame_iter, args.max_frames)
        for index, frame in enumerate(frame_iter):
            if writer is None:
                writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         float(getattr(capture, "_fps", 30.0)),
                                         (int(frame.left.shape[1] + frame.right.shape[1]),
                                          int(frame.left.shape[0])))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open output video {args.output}")
            result = process_frame(runtime, index, frame)
            if args.show_yolo_boxes:
                from lib.realtime.overlay import render_yolo_detections
                views = render_yolo_detections([frame.left, frame.right], result.detections,
                                               detection_frame=result.detection_ran)
            else:
                views = [frame.left, frame.right]
            side = np.concatenate(views, axis=1)
            writer.write(_normalize_writer_frame(side))
            records.write(json.dumps(result.to_jsonable(), sort_keys=True) + "\n")
        return 0
    finally:
        if capture is not None:
            capture.close()
        if writer is not None:
            writer.release()
        if records is not None:
            records.close()


if __name__ == "__main__":
    main()
