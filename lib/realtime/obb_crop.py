"""Create UmeTrack virtual crop cameras from calibrated YOLO OBB pixels."""

from numbers import Integral, Real

import numpy as np

from lib.common.crop import gen_crop_parameters_from_points


_DIRECTION_DISTANCE_MM = 1000.0
_FIT_TOLERANCE_PX = 1e-6
_FORWARD_Z_EPSILON = 1e-8


def _positive_integral(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integral value")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integral value")
    return int(value)


def _finite_real(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite numeric value")
    value = float(value)
    if not np.isfinite(value) or (positive and value <= 0.0):
        qualifier = "positive finite" if positive else "finite"
        raise ValueError(f"{name} must be a {qualifier} numeric value")
    return value


def _strict_convex_corners(corners):
    try:
        raw_points = np.asarray(corners)
    except (TypeError, ValueError) as exc:
        raise ValueError("corners must be finite numeric values with shape (4, 2)") from exc
    if raw_points.dtype.kind in {"O", "b", "c"}:
        raise ValueError("corners must be finite real numeric values with shape (4, 2)")
    try:
        points = np.asarray(raw_points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("corners must be finite numeric values with shape (4, 2)") from exc
    if points.shape != (4, 2) or not np.all(np.isfinite(points)):
        raise ValueError("corners must be finite numeric values with shape (4, 2)")

    edge_vectors = np.roll(points, -1, axis=0) - points
    scale = max(1.0, float(np.max(np.abs(points))))
    epsilon = np.finfo(np.float64).eps * scale
    if np.any(np.linalg.norm(edge_vectors, axis=1) <= epsilon):
        raise ValueError("corners must form a non-degenerate strict convex quadrilateral")

    next_edges = np.roll(edge_vectors, -1, axis=0)
    cross_products = (
        edge_vectors[:, 0] * next_edges[:, 1]
        - edge_vectors[:, 1] * next_edges[:, 0]
    )
    if np.any(np.abs(cross_products) <= epsilon * scale):
        raise ValueError("corners must form a non-degenerate strict convex quadrilateral")
    if not (np.all(cross_products > 0.0) or np.all(cross_products < 0.0)):
        raise ValueError("corners must form a strict convex quadrilateral in boundary order")
    return points


def sample_obb_boundary(corners, margin, width, height):
    """Expand an OBB and return its four corners, edge midpoints, and center.

    The returned pixels are clamped to the native source image.  They represent
    image directions only; no 3D hand depth is inferred from the OBB.
    """
    points = _strict_convex_corners(corners)
    margin = _finite_real(margin, "margin", positive=True)
    width = _positive_integral(width, "width")
    height = _positive_integral(height, "height")

    center = points.mean(axis=0)
    expanded = center + margin * (points - center)
    midpoints = 0.5 * (expanded + np.roll(expanded, -1, axis=0))
    samples = np.concatenate((expanded, midpoints, center[None, :]), axis=0)
    samples = np.clip(samples, (0.0, 0.0), (width - 1.0, height - 1.0))

    span = samples.max(axis=0) - samples.min(axis=0)
    if np.any(span < 2.0):
        raise ValueError("expanded and clamped OBB boundary has less than 2 px span")
    if np.unique(samples, axis=0).shape[0] != samples.shape[0]:
        raise ValueError("expanded and clamped OBB boundary is duplicate or degenerate")
    return np.asarray(samples, dtype=np.float64)


def _output_size(output_size):
    if type(output_size) is not tuple:
        raise ValueError("output_size must contain exactly two positive integral values")
    try:
        if len(output_size) != 2:
            raise ValueError
        width, height = output_size
    except (TypeError, ValueError) as exc:
        raise ValueError("output_size must contain exactly two positive integral values") from exc
    return (
        _positive_integral(width, "output_size"),
        _positive_integral(height, "output_size"),
    )


def _source_center(source_camera):
    try:
        transform = np.asarray(source_camera.camera_to_world_xf, dtype=np.float64)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("source_camera must provide a finite 4x4 camera_to_world_xf") from exc
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("source_camera must provide a finite 4x4 camera_to_world_xf")
    return transform[:3, 3]


def crop_camera_from_obb(
    source_camera,
    corners,
    output_size,
    hand_index,
    camera_angle,
    margin=1.4,
):
    """Build a directional virtual crop camera from one calibrated image OBB.

    Every calibrated OBB ray is placed at the same arbitrary 1000 mm distance.
    This is only a look-direction construction and does not expose or estimate
    a hand-depth value.
    """
    if isinstance(hand_index, (bool, np.bool_)) or not isinstance(hand_index, Integral):
        raise ValueError("hand_index must be exactly 0 or 1")
    if hand_index not in (0, 1):
        raise ValueError("hand_index must be exactly 0 or 1")
    output_size = _output_size(output_size)
    camera_angle = _finite_real(camera_angle, "camera_angle")

    try:
        source_width, source_height = source_camera.width, source_camera.height
    except AttributeError as exc:
        raise ValueError("source_camera must provide native width and height") from exc
    samples = sample_obb_boundary(corners, margin, source_width, source_height)
    source_center = _source_center(source_camera)

    try:
        rays = np.asarray(source_camera.window_to_eye(samples), dtype=np.float64)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("source_camera failed to produce calibrated rays") from exc
    if rays.shape != (9, 3) or not np.all(np.isfinite(rays)):
        raise ValueError("source_camera calibrated rays must have finite shape (9, 3)")
    ray_lengths = np.linalg.norm(rays, axis=1)
    if np.any(ray_lengths <= 1e-12):
        raise ValueError("source_camera calibrated rays cannot form a forward crop")
    if np.any(rays[:, 2] <= _FORWARD_Z_EPSILON):
        raise ValueError("source_camera calibrated rays must all face forward")
    rays = rays / ray_lengths[:, None]

    try:
        world_points = np.asarray(source_camera.eye_to_world(rays * _DIRECTION_DISTANCE_MM), dtype=np.float64)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("source_camera failed to transform calibrated rays to world points") from exc
    if world_points.shape != (9, 3) or not np.all(np.isfinite(world_points)):
        raise ValueError("calibrated ray world points must have finite shape (9, 3)")

    try:
        crop_camera = gen_crop_parameters_from_points(
            source_camera,
            world_points,
            output_size,
            mirror_img_x=hand_index == 1,
            camera_angle=camera_angle,
            focal_multiplier=1.0,
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        raise ValueError(f"unable to create crop camera from OBB rays: {exc}") from exc

    if not np.allclose(crop_camera.camera_to_world_xf[:3, 3], source_center, atol=1e-8):
        raise ValueError("crop camera failed to preserve the physical source camera center")
    crop_eye_points = crop_camera.world_to_eye(world_points)
    if not np.all(np.isfinite(crop_eye_points)) or np.any(crop_eye_points[:, 2] <= 1e-8):
        raise ValueError("calibrated OBB rays cannot form a forward crop camera")
    crop_pixels = crop_camera.eye_to_window(crop_eye_points)
    width, height = output_size
    if (
        not np.all(np.isfinite(crop_pixels))
        or np.any(crop_pixels[:, 0] < -_FIT_TOLERANCE_PX)
        or np.any(crop_pixels[:, 0] > width - 1.0 + _FIT_TOLERANCE_PX)
        or np.any(crop_pixels[:, 1] < -_FIT_TOLERANCE_PX)
        or np.any(crop_pixels[:, 1] > height - 1.0 + _FIT_TOLERANCE_PX)
    ):
        raise ValueError("crop camera does not contain every expanded OBB boundary sample")
    return crop_camera
