"""Create UmeTrack virtual crop cameras from calibrated YOLO OBB pixels.

``sample_obb_boundary`` deliberately retains the legacy nine-pixel diagnostic
contract. It is not the crop-fitting geometry: KB4 edges curve after ray
conversion, so fitting only those nine rays was empirically shown to miss an
edge by 0.199 px. The crop path therefore clips, densely samples, and validates
the full visible polygon independently.
"""

from numbers import Integral, Real

import numpy as np

from lib.common.crop import gen_crop_parameters_from_points


_DIRECTION_DISTANCE_MM = 1000.0
_FIT_TOLERANCE_PX = 1e-4
_FORWARD_Z_EPSILON = 1e-4
_FIT_SAMPLES_PER_EDGE = 65
_VALIDATION_SAMPLES_PER_EDGE = 513
_CHORD_ERROR_PX = 0.05
_MAX_SUBDIVISION_DEPTH = 10


def _positive_integral(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integral value")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integral value")
    return int(value)


def _finite_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite numeric value")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite numeric value")
    return value


def _strict_convex_corners(corners):
    """Validate detector geometry again at this calibrated-camera trust boundary."""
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


def _validate_margin(margin):
    margin = _finite_real(margin, "margin")
    if margin <= 0.0:
        raise ValueError("margin must be finite and greater than zero")
    return margin


def _dedupe_polygon(points):
    deduped = []
    for point in points:
        if not deduped or not np.allclose(point, deduped[-1], atol=1e-9, rtol=0.0):
            deduped.append(np.asarray(point, dtype=np.float64))
    if len(deduped) > 1 and np.allclose(deduped[0], deduped[-1], atol=1e-9, rtol=0.0):
        deduped.pop()
    return np.asarray(deduped, dtype=np.float64)


def _clip_polygon_half_plane(polygon, axis, bound, keep_greater):
    if len(polygon) == 0:
        return polygon
    result = []
    previous = polygon[-1]
    previous_inside = previous[axis] >= bound if keep_greater else previous[axis] <= bound
    for current in polygon:
        current_inside = current[axis] >= bound if keep_greater else current[axis] <= bound
        if current_inside != previous_inside:
            delta = current[axis] - previous[axis]
            if abs(delta) > 1e-12:
                fraction = (bound - previous[axis]) / delta
                result.append(previous + fraction * (current - previous))
        if current_inside:
            result.append(current)
        previous = current
        previous_inside = current_inside
    return _dedupe_polygon(result)


def _validate_clipped_polygon(polygon):
    if polygon.shape[0] < 3:
        raise ValueError("expanded OBB polygon has no usable image intersection")
    span = polygon.max(axis=0) - polygon.min(axis=0)
    signed_area = 0.5 * abs(
        np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
        - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))
    )
    if np.any(span < 2.0) or signed_area < 2.0:
        raise ValueError("expanded OBB clipped polygon has insufficient span or area")
    return polygon


def clip_expanded_obb_polygon(corners, margin, width, height):
    """Expand a strict convex OBB and clip it to the native image rectangle.

    This preserves every Sutherland-Hodgman intersection vertex rather than
    coordinate-wise clamping the four detector corners.
    """
    points = _strict_convex_corners(corners)
    margin = _validate_margin(margin)
    width = _positive_integral(width, "width")
    height = _positive_integral(height, "height")
    center = points.mean(axis=0)
    polygon = center + margin * (points - center)
    for axis, bound, keep_greater in (
        (0, 0.0, True),
        (0, width - 1.0, False),
        (1, 0.0, True),
        (1, height - 1.0, False),
    ):
        polygon = _clip_polygon_half_plane(polygon, axis, bound, keep_greater)
    return _validate_clipped_polygon(_dedupe_polygon(polygon))


def sample_obb_boundary(corners, margin, width, height):
    """Return the legacy clamped 9-point OBB diagnostic representation.

    This intentionally does not preserve clip-edge intersections. Callers that
    create a virtual camera must use ``clip_expanded_obb_polygon`` instead.
    """
    points = _strict_convex_corners(corners)
    margin = _validate_margin(margin)
    width = _positive_integral(width, "width")
    height = _positive_integral(height, "height")
    center = points.mean(axis=0)
    expanded = center + margin * (points - center)
    midpoints = 0.5 * (expanded + np.roll(expanded, -1, axis=0))
    samples = np.concatenate((expanded, midpoints, center[None, :]), axis=0)
    samples = np.clip(samples, (0.0, 0.0), (width - 1.0, height - 1.0))
    if np.ptp(samples[:, 0]) < 2.0 or np.ptp(samples[:, 1]) < 2.0:
        raise ValueError("expanded OBB diagnostic boundary has insufficient span")
    if np.unique(samples, axis=0).shape[0] != samples.shape[0]:
        raise ValueError("expanded OBB diagnostic boundary is duplicate or degenerate")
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


def _source_rays(source_camera, pixels):
    try:
        rays = np.asarray(source_camera.window_to_eye(pixels), dtype=np.float64)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("source_camera failed to produce calibrated rays") from exc
    if rays.shape != (len(pixels), 3) or not np.all(np.isfinite(rays)):
        raise ValueError("source_camera calibrated rays must have finite shape (N, 3)")
    lengths = np.linalg.norm(rays, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("source_camera calibrated rays cannot form a forward crop")
    return rays / lengths[:, None]


def _forward_boundary_intersection(source_camera, start, end, start_forward):
    low, high = (start, end) if start_forward else (end, start)
    for _ in range(48):
        midpoint = 0.5 * (low + high)
        ray = _source_rays(source_camera, midpoint[None, :])[0]
        if ray[2] > _FORWARD_Z_EPSILON:
            low = midpoint
        else:
            high = midpoint
    # Keep the returned point on the positive side of the source-eye boundary.
    return low


def _visible_edge_samples(source_camera, polygon, samples_per_edge):
    samples = []
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        segment = start + (end - start) * np.linspace(0.0, 1.0, samples_per_edge)[:, None]
        rays = _source_rays(source_camera, segment)
        forward = rays[:, 2] > _FORWARD_Z_EPSILON
        samples.extend(segment[forward])
        for index in np.flatnonzero(forward[:-1] != forward[1:]):
            samples.append(
                _forward_boundary_intersection(
                    source_camera, segment[index], segment[index + 1], forward[index]
                )
            )
    if not samples:
        return np.empty((0, 2), dtype=np.float64)
    return np.unique(np.asarray(samples, dtype=np.float64), axis=0)


def _world_points_from_source_pixels(source_camera, pixels):
    rays = _source_rays(source_camera, pixels)
    if np.any(rays[:, 2] <= _FORWARD_Z_EPSILON):
        raise ValueError("source_camera calibrated rays must all face forward")
    try:
        points = np.asarray(
            source_camera.eye_to_world(rays * _DIRECTION_DISTANCE_MM), dtype=np.float64
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("source_camera failed to transform calibrated rays to world points") from exc
    if points.shape != (len(pixels), 3) or not np.all(np.isfinite(points)):
        raise ValueError("calibrated ray world points must have finite shape (N, 3)")
    return points


def _make_crop_camera(source_camera, source_pixels, output_size, hand_index, camera_angle):
    world_points = _world_points_from_source_pixels(source_camera, source_pixels)
    try:
        return gen_crop_parameters_from_points(
            source_camera,
            world_points,
            output_size,
            mirror_img_x=hand_index == 1,
            camera_angle=camera_angle,
            focal_multiplier=1.0,
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        raise ValueError(f"unable to create crop camera from OBB rays: {exc}") from exc


def _project_source_pixels(source_camera, crop_camera, source_pixels):
    world_points = _world_points_from_source_pixels(source_camera, source_pixels)
    crop_eye = crop_camera.world_to_eye(world_points)
    if not np.all(np.isfinite(crop_eye)) or np.any(crop_eye[:, 2] <= _FORWARD_Z_EPSILON):
        raise ValueError("calibrated OBB rays cannot form a forward crop camera")
    pixels = crop_camera.eye_to_window(crop_eye)
    if not np.all(np.isfinite(pixels)):
        raise ValueError("crop camera produced non-finite OBB projections")
    return pixels


def _adaptive_visible_samples(source_camera, crop_camera, polygon):
    collected = []

    def visit(start, end, depth):
        midpoint = 0.5 * (start + end)
        source_pixels = np.stack((start, midpoint, end))
        rays = _source_rays(source_camera, source_pixels)
        forward = rays[:, 2] > _FORWARD_Z_EPSILON
        split = not np.all(forward == forward[0])
        if np.all(forward):
            projected = _project_source_pixels(source_camera, crop_camera, source_pixels)
            chord_error = np.linalg.norm(projected[1] - 0.5 * (projected[0] + projected[2]))
            split = split or chord_error > _CHORD_ERROR_PX
        if split and depth < _MAX_SUBDIVISION_DEPTH:
            visit(start, midpoint, depth + 1)
            visit(midpoint, end, depth + 1)
        else:
            collected.extend(source_pixels[forward])

    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        visit(start, end, 0)
    if not collected:
        return np.empty((0, 2), dtype=np.float64)
    return np.unique(np.asarray(collected, dtype=np.float64), axis=0)


def _validate_crop_contains(source_camera, crop_camera, source_pixels, output_size):
    if len(source_pixels) == 0:
        raise ValueError("expanded OBB has no usable forward boundary")
    projected = _project_source_pixels(source_camera, crop_camera, source_pixels)
    width, height = output_size
    if (
        np.any(projected[:, 0] < -_FIT_TOLERANCE_PX)
        or np.any(projected[:, 0] > width - 1.0 + _FIT_TOLERANCE_PX)
        or np.any(projected[:, 1] < -_FIT_TOLERANCE_PX)
        or np.any(projected[:, 1] > height - 1.0 + _FIT_TOLERANCE_PX)
    ):
        raise ValueError("crop camera does not contain every visible OBB boundary sample")


def crop_camera_from_obb(
    source_camera,
    corners,
    output_size,
    hand_index,
    camera_angle,
    margin=1.4,
):
    """Build a directional virtual crop camera from one calibrated image OBB.

    All generated points use the same arbitrary 1000 mm ray distance. This is
    directional construction only; the OBB neither estimates nor returns depth.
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
    source_center = _source_center(source_camera)

    original_polygon = clip_expanded_obb_polygon(corners, 1.0, source_width, source_height)
    original_support = _visible_edge_samples(source_camera, original_polygon, 17)
    if len(original_support) == 0:
        raise ValueError("original OBB has no usable forward camera rays")

    polygon = clip_expanded_obb_polygon(corners, margin, source_width, source_height)
    fitting_samples = _visible_edge_samples(source_camera, polygon, _FIT_SAMPLES_PER_EDGE)
    if len(fitting_samples) == 0:
        raise ValueError("expanded OBB has no usable forward camera rays")
    crop_camera = _make_crop_camera(
        source_camera, fitting_samples, output_size, hand_index, camera_angle
    )

    dense_samples = _visible_edge_samples(
        source_camera, polygon, _VALIDATION_SAMPLES_PER_EDGE
    )
    adaptive_samples = _adaptive_visible_samples(source_camera, crop_camera, polygon)
    all_samples = np.unique(np.concatenate((dense_samples, adaptive_samples)), axis=0)
    try:
        _validate_crop_contains(source_camera, crop_camera, all_samples, output_size)
    except ValueError:
        crop_camera = _make_crop_camera(
            source_camera, all_samples, output_size, hand_index, camera_angle
        )
        adaptive_samples = _adaptive_visible_samples(source_camera, crop_camera, polygon)
        all_samples = np.unique(np.concatenate((dense_samples, adaptive_samples)), axis=0)
        _validate_crop_contains(source_camera, crop_camera, all_samples, output_size)

    if not np.allclose(crop_camera.camera_to_world_xf[:3, 3], source_center, atol=1e-8):
        raise ValueError("crop camera failed to preserve the physical source camera center")
    return crop_camera
