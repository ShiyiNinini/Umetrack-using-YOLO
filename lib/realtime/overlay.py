"""Projection and drawing of UmeTrack landmarks on camera images."""

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from lib.common.camera import CameraModel
from lib.tracker.tracking_result import SingleHandPose
from lib.realtime.yolo_obb import ObbDetection


HAND_CONNECTIONS = (
    (5, 20),
    (5, 6), (6, 7), (7, 0),
    (20, 8), (8, 9), (9, 10), (10, 1),
    (20, 11), (11, 12), (12, 13), (13, 2),
    (20, 14), (14, 15), (15, 16), (16, 3),
    (20, 17), (17, 18), (18, 19), (19, 4),
)


@dataclass(frozen=True)
class HandStyle:
    color: Tuple[int, int, int]
    label: str


HAND_STYLES = {
    0: HandStyle((0, 255, 0), "L/0"),
    1: HandStyle((127, 0, 255), "R/1"),
}


def draw_obb(image: np.ndarray, corners: np.ndarray, color, label: str) -> np.ndarray:
    """Draw a rotated four-corner OBB without modifying *image*."""
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("image must be a grayscale or BGR numpy array")
    if image.ndim == 3 and (image.shape[2] != 3 or image.dtype != np.uint8):
        raise ValueError("image must be uint8 BGR")
    if image.ndim == 2 and image.dtype != np.uint8:
        raise ValueError("image must be uint8 grayscale")
    points = np.asarray(corners)
    if points.shape != (4, 2) or not np.issubdtype(points.dtype, np.number) or not np.isfinite(points).all():
        raise ValueError("corners must be finite numeric shape (4, 2)")
    if not isinstance(color, (tuple, list)) or len(color) != 3 or any(
        isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)) or not 0 <= int(c) <= 255
        for c in color
    ):
        raise ValueError("color must be three integer BGR channels")
    if not isinstance(label, str):
        raise ValueError("label must be a string")
    rendered = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    polygon = np.rint(points).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(rendered, [polygon], True, tuple(int(c) for c in color), 2, cv2.LINE_AA)
    if label:
        x, y = np.rint(points[0]).astype(int)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x = int(np.clip(x + 5, 0, max(0, rendered.shape[1] - tw - 1)))
        y = int(np.clip(y - 5, th + baseline, rendered.shape[0] - 1))
        cv2.putText(rendered, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, tuple(int(c) for c in color), 1, cv2.LINE_AA)
    return rendered


def render_yolo_detections(rendered_views, detections_by_view, *, detection_frame=False,
                           states=None, roi_sources=None, associations=None):
    """Overlay OBB detections on already-rendered stereo views on detector frames only."""
    views = [v.copy() for v in rendered_views]
    if not detection_frame:
        return views
    states, roi_sources = states or {}, roi_sources or {}
    if associations is not None:
        if not isinstance(associations, Mapping):
            raise ValueError("associations must be a mapping")
        for hand, per_view in associations.items():
            if isinstance(hand, (bool, np.bool_)) or not isinstance(hand, (int, np.integer)) or int(hand) not in (0, 1):
                raise ValueError("association hand index must be 0 or 1")
            if not isinstance(per_view, Mapping) or set(per_view) != {0, 1}:
                raise ValueError("each hand association must contain views 0 and 1")
            for view_idx, detection in per_view.items():
                if isinstance(view_idx, (bool, np.bool_)) or not isinstance(view_idx, (int, np.integer)) or int(view_idx) not in (0, 1):
                    raise ValueError("association view index must be 0 or 1")
                if not isinstance(detection, ObbDetection) or int(detection.view_index) != int(view_idx):
                    raise ValueError("association detection must match its view and be ObbDetection")
                if int(view_idx) >= len(views):
                    raise ValueError("association view index out of range")
                confidence = float(detection.confidence)
                if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                    raise ValueError("detection confidence must be finite and in [0, 1]")
                style = HAND_STYLES[int(hand)]
                state = states.get(int(hand), "")
                source = roi_sources.get(int(hand), "yolo")
                label = f"{style.label} OBB {confidence:.2f} {state} ROI:{source}".strip()
                views[int(view_idx)] = draw_obb(views[int(view_idx)], detection.corners, style.color, label)
        return views
    if isinstance(detections_by_view, Mapping):
        items = list(detections_by_view.items())
    elif isinstance(detections_by_view, Sequence) and not isinstance(detections_by_view, (str, bytes)):
        if len(detections_by_view) != len(views):
            raise ValueError("detections_by_view sequence must contain one entry per rendered view")
        items = list(enumerate(detections_by_view))
    elif detections_by_view is None:
        items = []
    else:
        raise ValueError("detections_by_view must be a mapping or indexed view sequence")
    for view_idx, detections in items:
        if isinstance(view_idx, (bool, np.bool_)) or not isinstance(view_idx, (int, np.integer)):
            raise ValueError("detection view index must be an integer")
        view_idx = int(view_idx)
        if view_idx not in range(len(views)):
            raise ValueError(f"detection view index out of range: {view_idx}")
        if detections is None:
            detections = ()
        if isinstance(detections, (str, bytes, Mapping)):
            raise ValueError("detections for a view must be a sequence")
        try:
            iterator = iter(detections)
        except TypeError as error:
            raise ValueError("detections for a view must be iterable") from error
        for detection in iterator:
            if isinstance(detection, Mapping):
                corners = detection.get("corners")
                confidence = detection.get("confidence")
                hand = detection.get("hand_index", detection.get("hand_hint", 0))
            else:
                corners = getattr(detection, "corners", None)
                confidence = getattr(detection, "confidence", None)
                hand = getattr(detection, "hand_index", getattr(detection, "hand_hint", 0))
            if corners is None or confidence is None:
                raise ValueError("detection must provide corners and confidence")
            if isinstance(confidence, (bool, np.bool_)):
                raise ValueError("detection confidence must be finite numeric")
            try:
                confidence = float(confidence)
            except (TypeError, ValueError) as error:
                raise ValueError("detection confidence must be finite numeric") from error
            if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("detection confidence must be finite and in [0, 1]")
            if isinstance(hand, (bool, np.bool_)) or not isinstance(hand, (int, np.integer)):
                raise ValueError("detection hand index must be an integer")
            hand = int(hand)
            style = HAND_STYLES.get(int(hand), HAND_STYLES[0])
            state = states.get(int(hand), "")
            source = roi_sources.get(int(hand), "yolo")
            label = f"{style.label} OBB {float(confidence):.2f} {state} ROI:{source}".strip()
            views[view_idx] = draw_obb(views[view_idx], corners, style.color, label)
    return views


draw_yolo_detections = render_yolo_detections


def project_landmarks(
    camera: CameraModel, landmarks_world: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    landmarks_world = np.asarray(landmarks_world, dtype=np.float64)
    eye_points = camera.world_to_eye(landmarks_world)
    pixels = camera.eye_to_window(eye_points)
    visible = (
        np.isfinite(pixels).all(axis=1)
        & (eye_points[:, 2] > 0.0)
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < camera.width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < camera.height)
    )
    return pixels, visible


def draw_landmarks(
    image: np.ndarray,
    pixels: np.ndarray,
    visible: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    label: Optional[str] = None,
    label_pixel: Optional[np.ndarray] = None,
) -> np.ndarray:
    if image.ndim == 2:
        rendered = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3:
        rendered = image.copy()
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    pixels = np.asarray(pixels)
    visible = np.asarray(visible, dtype=bool)
    for start, end in HAND_CONNECTIONS:
        if start < len(pixels) and end < len(pixels) and visible[start] and visible[end]:
            cv2.line(
                rendered,
                tuple(np.rint(pixels[start]).astype(int)),
                tuple(np.rint(pixels[end]).astype(int)),
                color,
                2,
                cv2.LINE_AA,
            )
    for pixel, is_visible in zip(pixels, visible):
        if is_visible:
            cv2.circle(
                rendered,
                tuple(np.rint(pixel).astype(int)),
                3,
                color,
                -1,
                cv2.LINE_AA,
            )
    if label and label_pixel is not None:
        label_pixel = np.asarray(label_pixel, dtype=np.float64)
        if (
            label_pixel.shape == (2,)
            and np.isfinite(label_pixel).all()
            and 0 <= label_pixel[0] < rendered.shape[1]
            and 0 <= label_pixel[1] < rendered.shape[0]
        ):
            origin = tuple(np.rint(label_pixel + np.array([8.0, -8.0])).astype(int))
            cv2.putText(
                rendered,
                label,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
    return rendered


def format_hand_labels(hand_counts: Dict[int, int]) -> str:
    labels = {0: "left", 1: "right"}
    return ",".join(labels.get(index, str(index)) for index in sorted(hand_counts)) or "none"


def wrist_separation_mm(hand_poses: Dict[int, SingleHandPose]) -> Optional[float]:
    if len(hand_poses) != 2:
        return None
    wrists = [
        np.asarray(hand_poses[index].wrist_xform, dtype=np.float64)[:3, 3]
        for index in sorted(hand_poses)
    ]
    return float(np.linalg.norm(wrists[0] - wrists[1]))


def format_tracking_diagnostics(
    view_detection_counts: Optional[Tuple[int, int]],
    reprojection_errors_px: Optional[Dict[int, float]],
    wrist_separation: Optional[float],
) -> str:
    detection_text = (
        "det=-/-"
        if view_detection_counts is None
        else f"det={view_detection_counts[0]}/{view_detection_counts[1]}"
    )
    parts = [detection_text]
    if wrist_separation is not None:
        parts.append(f"sep={wrist_separation:.1f}mm")
    errors = reprojection_errors_px or {}
    if errors:
        labels = {0: "L", 1: "R"}
        parts.append(
            "err="
            + ",".join(
                f"{labels.get(hand_idx, hand_idx)}:{errors[hand_idx]:.1f}"
                for hand_idx in sorted(errors)
            )
        )
    return " ".join(parts)


def diagnostics_to_jsonable(
    view_detection_counts: Optional[Tuple[int, int]],
    reprojection_errors_px: Optional[Dict[int, float]],
    wrist_separation: Optional[float],
) -> Dict:
    return {
        "view_detection_counts": (
            list(view_detection_counts) if view_detection_counts is not None else None
        ),
        "reprojection_errors_px": {
            str(hand_idx): float(error)
            for hand_idx, error in (reprojection_errors_px or {}).items()
        },
        "wrist_separation_mm": wrist_separation,
    }


def make_preview_image(
    frame,
    input_frame,
    hand_counts: Dict[int, int],
    landmark_sets: Optional[Dict[int, np.ndarray]] = None,
    wrist_points: Optional[Dict[int, np.ndarray]] = None,
    view_detection_counts: Optional[Tuple[int, int]] = None,
    reprojection_errors_px: Optional[Dict[int, float]] = None,
    wrist_separation: Optional[float] = None,
    tracking_mode: str = "",
    fps: float = 0.0,
    inference_ms: float = 0.0,
    palm_roi_boxes: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    palm_states: Optional[Dict[int, str]] = None,
) -> np.ndarray:
    rendered_views = [
        cv2.cvtColor(frame.left, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(frame.right, cv2.COLOR_GRAY2BGR),
    ]
    for hand_idx, landmarks in (landmark_sets or {}).items():
        style = HAND_STYLES.get(hand_idx, HAND_STYLES[0])
        wrist = (wrist_points or {}).get(hand_idx)
        for view_idx, view in enumerate(input_frame.views):
            pixels, visible = project_landmarks(view.camera, landmarks)
            label_pixel = None
            if wrist is not None:
                projected, wrist_visible = project_landmarks(
                    view.camera, np.asarray(wrist)[None, :]
                )
                if wrist_visible[0]:
                    label_pixel = projected[0]
            rendered_views[view_idx] = draw_landmarks(
                rendered_views[view_idx],
                pixels,
                visible,
                color=style.color,
                label=style.label,
                label_pixel=label_pixel,
            )
    for hand_idx, per_view_boxes in (palm_roi_boxes or {}).items():
        style = HAND_STYLES.get(hand_idx, HAND_STYLES[0])
        for view_idx, bbox in per_view_boxes.items():
            if view_idx not in (0, 1):
                continue
            image = rendered_views[view_idx]
            x0, y0, x1, y1 = np.rint(bbox).astype(int)
            x0 = int(np.clip(x0, 0, image.shape[1] - 1))
            x1 = int(np.clip(x1, 0, image.shape[1] - 1))
            y0 = int(np.clip(y0, 0, image.shape[0] - 1))
            y1 = int(np.clip(y1, 0, image.shape[0] - 1))
            cv2.rectangle(image, (x0, y0), (x1, y1), style.color, 2)
            state = (palm_states or {}).get(hand_idx, "")
            cv2.putText(
                image,
                f"{style.label} ROI {state}".strip(),
                (x0, max(14, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                style.color,
                1,
                cv2.LINE_AA,
            )
    left, right = rendered_views
    if left.shape[0] != right.shape[0]:
        right = cv2.resize(right, (right.shape[1], left.shape[0]))
    preview = np.hstack([left, right])
    split_x = left.shape[1]
    cv2.line(preview, (split_x, 0), (split_x, preview.shape[0] - 1), (0, 255, 255), 1)
    cv2.putText(
        preview, "left", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
    )
    cv2.putText(
        preview,
        "right",
        (split_x + 12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    status = (
        f"views={len(input_frame.views)} "
        f"hands={len(hand_counts)} hand={format_hand_labels(hand_counts)} "
        f"{format_tracking_diagnostics(view_detection_counts, reprojection_errors_px, wrist_separation)} "
        f"dt={frame.timestamp_delta_ms:.1f}ms "
        f"{tracking_mode} fps={fps:.1f} infer={inference_ms:.1f}ms"
    )
    cv2.putText(
        preview,
        status,
        (12, preview.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return preview
