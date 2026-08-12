"""Stereo geometry used to initialize realtime UmeTrack crops."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from lib.common.camera import CameraModel


@dataclass(frozen=True)
class TriangulationResult:
    points_world: np.ndarray
    valid: np.ndarray
    reprojection_errors_px: np.ndarray

    @property
    def valid_count(self) -> int:
        return int(self.valid.sum())

    @property
    def median_reprojection_error_px(self) -> float:
        if not np.any(self.valid):
            return float("inf")
        return float(np.median(self.reprojection_errors_px[self.valid]))


def world_ray(camera: CameraModel, pixel: np.ndarray):
    """Return a calibrated viewing ray as ``(world_origin, unit_direction)``."""
    origin = np.asarray(camera.camera_to_world_xf[:3, 3], dtype=np.float64)
    eye_ray = np.asarray(camera.window_to_eye(pixel), dtype=np.float64)
    world_point = np.asarray(camera.eye_to_world(eye_ray), dtype=np.float64)
    direction = world_point - origin
    direction /= np.linalg.norm(direction)
    return origin, direction


def closest_ray_midpoint(origin0, direction0, origin1, direction1):
    """Return the midpoint of the closest points on two infinite world rays."""
    system = np.column_stack((direction0, -direction1))
    parameters, _, _, _ = np.linalg.lstsq(system, origin1 - origin0, rcond=None)
    point0 = origin0 + direction0 * parameters[0]
    point1 = origin1 + direction1 * parameters[1]
    return (point0 + point1) * 0.5


def triangulate_landmarks(
    cameras: Sequence[CameraModel],
    left_pixels: np.ndarray,
    right_pixels: np.ndarray,
    min_depth_mm: float = 100.0,
    max_depth_mm: float = 1000.0,
    max_reprojection_error_px: float = 8.0,
) -> TriangulationResult:
    if len(cameras) != 2:
        raise ValueError("Stereo triangulation requires exactly two cameras")
    left_pixels = np.asarray(left_pixels, dtype=np.float64)
    right_pixels = np.asarray(right_pixels, dtype=np.float64)
    if left_pixels.shape != right_pixels.shape or left_pixels.ndim != 2 or left_pixels.shape[1] != 2:
        raise ValueError("Left and right pixels must both have shape (N, 2)")

    points = np.full((len(left_pixels), 3), np.nan, dtype=np.float64)
    errors = np.full(len(left_pixels), np.inf, dtype=np.float64)
    valid = np.zeros(len(left_pixels), dtype=bool)
    for index, (left_pixel, right_pixel) in enumerate(zip(left_pixels, right_pixels)):
        if not np.all(np.isfinite(left_pixel)) or not np.all(np.isfinite(right_pixel)):
            continue
        left_origin, left_direction = world_ray(cameras[0], left_pixel)
        right_origin, right_direction = world_ray(cameras[1], right_pixel)
        point = closest_ray_midpoint(
            left_origin, left_direction, right_origin, right_direction
        )
        left_eye = cameras[0].world_to_eye(point)
        right_eye = cameras[1].world_to_eye(point)
        if not (
            min_depth_mm <= left_eye[2] <= max_depth_mm
            and min_depth_mm <= right_eye[2] <= max_depth_mm
        ):
            continue
        left_reprojected = cameras[0].eye_to_window(left_eye)
        right_reprojected = cameras[1].eye_to_window(right_eye)
        error = 0.5 * (
            np.linalg.norm(left_reprojected - left_pixel)
            + np.linalg.norm(right_reprojected - right_pixel)
        )
        if error > max_reprojection_error_px:
            continue
        points[index] = point
        errors[index] = error
        valid[index] = True
    return TriangulationResult(points, valid, errors)


def coarse_wrist_pose(
    landmarks_world: np.ndarray, hand_index: int = 0
) -> np.ndarray:
    landmarks_world = np.asarray(landmarks_world, dtype=np.float64)
    if landmarks_world.shape != (21, 3):
        raise ValueError("Expected 21 triangulated xyz landmarks")
    required = landmarks_world[[0, 5, 9, 17]]
    if not np.all(np.isfinite(required)):
        raise ValueError("Wrist and palm MCP landmarks are required")

    # UmeTrack's canonical +X runs from wrist toward the fingers and +Z runs
    # across the palm from pinky to index. Build the world rotation in that
    # convention so the neutral generic hand produces a valid initial crop.
    x_axis = landmarks_world[9] - landmarks_world[0]
    z_hint = landmarks_world[5] - landmarks_world[17]
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_hint, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)

    wrist_xform = np.eye(4, dtype=np.float32)
    wrist_xform[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    if hand_index == 1:
        # landmarks_from_hand_pose mirrors this column again for right hands.
        wrist_xform[:3, 0] *= -1.0
    wrist_xform[:3, 3] = landmarks_world[0]
    return wrist_xform
