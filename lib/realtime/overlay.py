"""Projection and drawing of UmeTrack landmarks on camera images."""

from typing import Tuple

import cv2
import numpy as np

from lib.common.camera import CameraModel


HAND_CONNECTIONS = (
    (5, 20),
    (5, 6), (6, 7), (7, 0),
    (20, 8), (8, 9), (9, 10), (10, 1),
    (20, 11), (11, 12), (12, 13), (13, 2),
    (20, 14), (14, 15), (15, 16), (16, 3),
    (20, 17), (17, 18), (18, 19), (19, 4),
)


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
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
    for pixel, is_visible in zip(pixels, visible):
        if is_visible:
            cv2.circle(
                rendered,
                tuple(np.rint(pixel).astype(int)),
                3,
                (0, 255, 0),
                -1,
                cv2.LINE_AA,
            )
    return rendered
