"""Native-pixel YOLO OBB detection adapter for a two-view stereo batch.

This module deliberately only normalizes detector output.  Its ``hand_hint``
is a class-derived soft hint; it does not associate hands between views.
"""

from dataclasses import dataclass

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
        corners = np.asarray(self.corners, dtype=np.float64).reshape(4, 2).copy()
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
    items = names.items() if hasattr(names, "items") else enumerate(names)
    return {int(key): str(value) for key, value in items}


def validate_obb_model(model):
    """Return a model only when its task and class-map contract is exact."""
    task = getattr(model, "task", None)
    received_names = getattr(model, "names", None)
    try:
        names = _normalise_names(received_names)
    except (TypeError, ValueError):
        names = received_names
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


def _orientation(a, b, c):
    first = b - a
    second = c - a
    return float(first[0] * second[1] - first[1] * second[0])


def _segments_intersect(a, b, c, d):
    first = _orientation(a, b, c) * _orientation(a, b, d)
    second = _orientation(c, d, a) * _orientation(c, d, b)
    return first < 0.0 and second < 0.0


def _is_valid_quadrilateral(corners):
    return (
        np.isfinite(corners).all()
        and _shoelace_area(corners) > 1e-9
        and not _segments_intersect(corners[0], corners[1], corners[2], corners[3])
        and not _segments_intersect(corners[1], corners[2], corners[3], corners[0])
    )


def detections_from_result(result, view_index, confidence):
    """Normalize one Ultralytics result into at most two valid OBB detections."""
    if result.obb is None:
        return []
    obb = result.obb
    corners = _as_numpy(obb.xyxyxyxy).reshape(-1, 4, 2).astype(np.float64)
    classes = _as_numpy(obb.cls).reshape(-1)
    confidences = _as_numpy(obb.conf).reshape(-1)
    if not (len(corners) == len(classes) == len(confidences)):
        raise ValueError("YOLO OBB fields have inconsistent detection counts")

    detections = []
    for candidate_corners, candidate_class, candidate_confidence in zip(
        corners, classes, confidences
    ):
        class_id = int(candidate_class)
        score = float(candidate_confidence)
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
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if imgsz <= 0:
            raise ValueError("imgsz must be positive")
        if model is None:
            from ultralytics import YOLO

            model = YOLO(model_path)
        self.model = validate_obb_model(model)
        self.confidence = float(confidence)
        self.imgsz = imgsz
        self.device = device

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
