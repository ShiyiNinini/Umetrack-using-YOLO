"""Shared fixed camera-to-user axis mapping; does not compensate head motion."""
from __future__ import annotations
import numpy as np


def camera_to_user(point, right_axis_camera=(1.0, 0.0, 0.0), up_axis_camera=(0.0, -1.0, 0.0)):
    right = np.asarray(right_axis_camera, dtype=float)
    up = np.asarray(up_axis_camera, dtype=float)
    if (right.shape != (3,) or up.shape != (3,) or not np.isfinite([right, up]).all()
            or not np.isclose(np.linalg.norm(right), 1) or not np.isclose(np.linalg.norm(up), 1)
            or not np.isclose(np.dot(right, up), 0)):
        raise ValueError('user right/up axes must be finite orthogonal unit vectors')
    # Depth sign is immaterial for swipe's absolute depth constraint.
    forward = np.cross(up, right)
    return np.asarray([right, up, forward]) @ np.asarray(point, dtype=float)
