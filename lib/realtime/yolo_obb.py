"""Native-pixel YOLO OBB detection adapter for a two-view stereo batch.

This module deliberately only normalizes detector output.  Its ``hand_hint``
is a class-derived soft hint; it does not associate hands between views.
"""

from dataclasses import dataclass
import numbers
from collections.abc import Mapping

import numpy as np


EXPECTED_NAMES = {0: "left_hand", 1: "right_hand"}


@dataclass(frozen=True)
class ObbDetection:
    """One native source-image OBB detection; ``hand_hint`` is not an identity."""

    view_index: int
    class_id: int
    hand_hint: int
    confidence: float
    corners: np.ndarray

    def __post_init__(self):
        raw_corners = np.asarray(self.corners)
        if raw_corners.shape != (4, 2):
            raise ValueError(
                "ObbDetection corners must have shape (4, 2); "
                f"received {raw_corners.shape}"
            )
        try:
            corners = raw_corners.astype(np.float64, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError("ObbDetection corners must be numeric") from error
        corners.setflags(write=False)
        object.__setattr__(self, "corners", corners)
        object.__setattr__(self, "confidence", float(self.confidence))

    @property
    def center(self) -> np.ndarray:
        center = self.corners.mean(axis=0, dtype=np.float64)
        center.setflags(write=False)
        return center

    @property
    def diagonal(self) -> np.float64:
        return np.float64(np.linalg.norm(self.corners[2] - self.corners[0]))


def _as_numpy(value):
    """Convert torch-style values and plain test doubles to numpy arrays."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _normalise_names(names):
    if not isinstance(names, Mapping):
        raise ValueError("model names must be a mapping")
    normalised = {}
    for key, value in names.items():
        if isinstance(key, str):
            if key not in ("0", "1"):
                raise ValueError(f"model names has noncanonical string key {key!r}")
            normalised_key = int(key)
        elif isinstance(key, (bool, np.bool_)):
            raise ValueError(f"model names key {key!r} must not be boolean")
        elif isinstance(key, numbers.Integral):
            normalised_key = int(key)
        else:
            raise ValueError(f"model names key {key!r} must be an integer or '0'/'1'")
        if normalised_key in normalised:
            raise ValueError(
                f"model names has duplicate normalized key {normalised_key!r}"
            )
        if not isinstance(value, str):
            raise ValueError(
                f"model names value for key {key!r} must be a string, got {type(value).__name__}"
            )
        normalised[normalised_key] = value
    extra_keys = set(normalised) - set(EXPECTED_NAMES)
    if extra_keys:
        raise ValueError(f"model names has extra keys {sorted(extra_keys)!r}")
    return normalised


def validate_obb_model(model):
    """Return a model only when its task and class-map contract is exact."""
    task = getattr(model, "task", None)
    received_names = getattr(model, "names", None)
    try:
        names = _normalise_names(received_names)
    except ValueError as error:
        raise ValueError(
            "YOLO OBB model names contract is invalid: "
            f"{error}; received names={received_names!r}"
        ) from error
    if task != "obb" or names != EXPECTED_NAMES:
        raise ValueError(
            "YOLO OBB model contract mismatch: expected "
            f"task='obb', names={EXPECTED_NAMES}; received task={task!r}, "
            f"names={names!r}"
        )
    return model


def _shoelace_area(corners):
    x = corners[:, 0]
    y = corners[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _is_valid_quadrilateral(corners):
    """Accept only a simple, strictly convex, nondegenerate quadrilateral."""
    epsilon = 1e-9
    if not np.isfinite(corners).all() or _shoelace_area(corners) <= epsilon:
        return False
    edges = np.roll(corners, -1, axis=0) - corners
    if np.any(np.linalg.norm(edges, axis=1) <= epsilon):
        return False
    next_edges = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    return bool(np.all(turns > epsilon) or np.all(turns < -epsilon))


def _normalise_detection_arrays(obb):
    corners = _as_numpy(obb.xyxyxyxy)
    classes = _as_numpy(obb.cls)
    confidences = _as_numpy(obb.conf)
    if corners.ndim != 3 or corners.shape[1:] != (4, 2):
        raise ValueError(
            "YOLO OBB xyxyxyxy must have shape (N, 4, 2); "
            f"received {corners.shape}"
        )
    if classes.ndim != 1 or confidences.ndim != 1:
        raise ValueError(
            "YOLO OBB cls and conf must each have shape (N,); received "
            f"cls={classes.shape}, conf={confidences.shape}"
        )
    if not (len(corners) == len(classes) == len(confidences)):
        raise ValueError(
            "YOLO OBB fields have inconsistent detection counts: "
            f"corners={len(corners)}, cls={len(classes)}, conf={len(confidences)}"
        )
    raw_classes = classes
    try:
        corners = corners.astype(np.float64, copy=False)
        classes = classes.astype(np.float64, copy=False)
        confidences = confidences.astype(np.float64, copy=False)
    except (TypeError, ValueError) as error:
        raise ValueError("YOLO OBB corners, class, and confidence values must be numeric") from error
    return corners, raw_classes, classes, confidences


def detections_from_result(result, view_index, confidence):
    """Normalize one Ultralytics result into at most two valid OBB detections."""
    confidence = _finite_real(confidence, "confidence")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    view_index = _view_index(view_index)
    if result.obb is None:
        return []
    obb = result.obb
    corners, raw_classes, classes, confidences = _normalise_detection_arrays(obb)

    detections = []
    for candidate_corners, raw_class, candidate_class, candidate_confidence in zip(
        corners, raw_classes, classes, confidences
    ):
        score = float(candidate_confidence)
        if (
            isinstance(raw_class, (bool, np.bool_))
            or not np.isfinite(candidate_class)
            or candidate_class != np.floor(candidate_class)
        ):
            continue
        class_id = int(candidate_class)
        if (
            not np.isfinite(score)
            or score < confidence
            or class_id not in EXPECTED_NAMES
            or not _is_valid_quadrilateral(candidate_corners)
        ):
            continue
        detections.append(
            ObbDetection(
                view_index=int(view_index),
                class_id=class_id,
                hand_hint=class_id,
                confidence=score,
                corners=candidate_corners,
            )
        )
    return sorted(detections, key=lambda item: item.confidence, reverse=True)[:2]


class YoloObbDetector:
    def __init__(self, model_path, confidence=0.25, imgsz=640, device="cpu", model=None):
        confidence = _finite_real(confidence, "confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        imgsz = _finite_real(imgsz, "imgsz")
        if imgsz <= 0 or not imgsz.is_integer():
            raise ValueError("imgsz must be a positive integral numeric value")
        self.model_path = str(model_path)
        if model is None:
            from ultralytics import YOLO

            model = YOLO(self.model_path)
        self.model = validate_obb_model(model)
        self.confidence = confidence
        self.imgsz = int(imgsz)
        self.device = str(device)

    def detect(self, images):
        if len(images) != 2:
            raise ValueError("YOLO OBB detector requires exactly 2 images")
        results = self.model.predict(
            images,
            imgsz=self.imgsz,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        if len(results) != 2:
            raise ValueError("YOLO OBB detector requires exactly 2 results")
        return [
            detections_from_result(result, view_index, self.confidence)
            for view_index, result in enumerate(results)
        ]


def _finite_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite numeric value")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite numeric value")
    return number


def _view_index(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError("view_index must be an integral non-boolean value of 0 or 1")
    value = int(value)
    if value not in (0, 1):
        raise ValueError("view_index must be 0 or 1")
    return value
