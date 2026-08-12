"""Projection and drawing of UmeTrack landmarks on camera images."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from lib.common.camera import CameraModel
from lib.tracker.tracking_result import SingleHandPose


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
    1: HandStyle((255, 0, 255), "R/1"),
}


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
