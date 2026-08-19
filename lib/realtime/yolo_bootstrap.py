"""Stereo association and crop-camera seeds for native-image YOLO OBBs.

Pair costs are deliberately dimensionless and lower is better.  The default
gates are 8 pixels mean center reprojection error, 30 mm closest-ray
separation, a 4:1 OBB diagonal ratio (``abs(log(ratio)) <= log(4)``), and one
mean OBB diagonal of normalized vertical-center difference.  Class labels add
only a 0.25 soft penalty when the two views disagree; they never invalidate a
geometrically valid pair.
"""

from dataclasses import dataclass
from itertools import combinations, permutations
import math
import numbers
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from lib.common.camera import CameraModel, PinholePlaneCameraModel
from lib.realtime.geometry import closest_ray_midpoint, world_ray
from lib.realtime.obb_crop import crop_camera_from_obb
from lib.realtime.yolo_obb import ObbDetection


DEFAULT_MAX_REPROJECTION_ERROR_PX = 8.0
DEFAULT_MAX_RAY_SEPARATION_MM = 30.0
DEFAULT_MAX_LOG_DIAGONAL_RATIO = math.log(4.0)
DEFAULT_MAX_VERTICAL_CENTER_DIFFERENCE = 1.0
DEFAULT_MIN_RAY_ANGLE_SINE = 1.0e-6
HANDEDNESS_DISAGREEMENT_PENALTY = 0.25
TEMPORAL_DISTANCE_TIE_DECIMALS = 6


@dataclass(frozen=True)
class PairGeometry:
    """Immutable geometric measurement for one possible stereo OBB pair."""

    world_point: np.ndarray
    cost: float
    reprojection_error_px: float
    ray_separation_mm: float
    log_diagonal_ratio: float
    vertical_center_difference: float
    handedness_disagreement_penalty: float

    def __post_init__(self):
        try:
            point = np.asarray(self.world_point, dtype=np.float64).copy()
        except (TypeError, ValueError) as error:
            raise ValueError("world_point must be a finite numeric array") from error
        if point.shape != (3,):
            raise ValueError("world_point must have shape (3,)")
        if not np.all(np.isfinite(point)):
            raise ValueError("world_point must be finite")
        point.setflags(write=False)
        object.__setattr__(self, "world_point", point)
        for name in (
            "cost", "reprojection_error_px", "ray_separation_mm",
            "log_diagonal_ratio", "vertical_center_difference",
            "handedness_disagreement_penalty",
        ):
            value = _finite_real(getattr(self, name), name)
            if value < 0.0:
                raise ValueError("%s must be nonnegative" % name)
            object.__setattr__(self, name, value)

    @property
    def score(self) -> float:
        """Alias used by callers that describe the pair cost as a score."""
        return self.cost


@dataclass(frozen=True)
class StereoObbPair:
    """A nonconflicting left/right detection pair and its geometry."""

    left_index: int
    right_index: int
    left: ObbDetection
    right: ObbDetection
    geometry: PairGeometry


@dataclass(frozen=True)
class YoloHandSeed:
    hand_index: int
    crop_cameras: Dict[int, PinholePlaneCameraModel]
    detections: Dict[int, ObbDetection]
    association_score: float

    def __post_init__(self):
        if (
            isinstance(self.hand_index, (bool, np.bool_))
            or not isinstance(self.hand_index, numbers.Integral)
            or self.hand_index not in (0, 1)
        ):
            raise ValueError("hand_index must be exactly 0 or 1")
        object.__setattr__(self, "hand_index", int(self.hand_index))
        if not isinstance(self.crop_cameras, Mapping) or not isinstance(self.detections, Mapping):
            raise ValueError("crop_cameras and detections must be mappings")
        expected = {0, 1}
        for name, values in (("crop_cameras", self.crop_cameras), ("detections", self.detections)):
            if any(isinstance(key, (bool, np.bool_)) or not isinstance(key, numbers.Integral) for key in values):
                raise ValueError("%s keys must be exactly 0 and 1" % name)
            if set(values) != expected:
                raise ValueError("%s keys must be exactly 0 and 1" % name)
        crops = {}
        for view_index in (0, 1):
            camera = self.crop_cameras[view_index]
            if not isinstance(camera, PinholePlaneCameraModel):
                raise ValueError("crop_cameras values must be PinholePlaneCameraModel")
            crops[view_index] = camera
        detections = {}
        for view_index in (0, 1):
            detection = self.detections[view_index]
            if not isinstance(detection, ObbDetection) or detection.view_index != view_index:
                raise ValueError("detections values must match view indices 0 and 1")
            detections[view_index] = detection
        object.__setattr__(self, "crop_cameras", MappingProxyType(crops))
        object.__setattr__(self, "detections", MappingProxyType(detections))
        score = _finite_real(self.association_score, "association_score")
        object.__setattr__(self, "association_score", score)


def _finite_real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError("%s must be a finite numeric value" % name)
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("%s must be a finite numeric value" % name)
    return value


def _positive_finite(value, name: str) -> float:
    value = _finite_real(value, name)
    if value <= 0.0:
        raise ValueError("%s must be positive" % name)
    return value


def _validate_pair_thresholds(
    min_depth_mm,
    max_depth_mm,
    max_reprojection_error_px,
    max_ray_separation_mm,
    max_log_diagonal_ratio,
    max_vertical_center_difference,
    min_ray_angle_sine,
):
    min_depth_mm = _positive_finite(min_depth_mm, "min_depth_mm")
    max_depth_mm = _positive_finite(max_depth_mm, "max_depth_mm")
    if max_depth_mm <= min_depth_mm:
        raise ValueError("max_depth_mm must be greater than min_depth_mm")
    max_reprojection_error_px = _positive_finite(
        max_reprojection_error_px, "max_reprojection_error_px"
    )
    max_ray_separation_mm = _positive_finite(
        max_ray_separation_mm, "max_ray_separation_mm"
    )
    max_log_diagonal_ratio = _positive_finite(
        max_log_diagonal_ratio, "max_log_diagonal_ratio"
    )
    max_vertical_center_difference = _positive_finite(
        max_vertical_center_difference, "max_vertical_center_difference"
    )
    min_ray_angle_sine = _positive_finite(min_ray_angle_sine, "min_ray_angle_sine")
    if min_ray_angle_sine >= 1.0:
        raise ValueError("min_ray_angle_sine must be less than 1")
    return (
        min_depth_mm,
        max_depth_mm,
        max_reprojection_error_px,
        max_ray_separation_mm,
        max_log_diagonal_ratio,
        max_vertical_center_difference,
        min_ray_angle_sine,
    )


def pair_geometry(
    cameras: Sequence[CameraModel],
    left: ObbDetection,
    right: ObbDetection,
    min_depth_mm: float = 100.0,
    max_depth_mm: float = 1000.0,
    *,
    max_reprojection_error_px: float = DEFAULT_MAX_REPROJECTION_ERROR_PX,
    max_ray_separation_mm: float = DEFAULT_MAX_RAY_SEPARATION_MM,
    max_log_diagonal_ratio: float = DEFAULT_MAX_LOG_DIAGONAL_RATIO,
    max_vertical_center_difference: float = DEFAULT_MAX_VERTICAL_CENTER_DIFFERENCE,
    min_ray_angle_sine: float = DEFAULT_MIN_RAY_ANGLE_SINE,
) -> Optional[PairGeometry]:
    """Measure one view-0/view-1 candidate, or return ``None`` when gated out."""
    if len(cameras) != 2:
        raise ValueError("pair_geometry requires exactly 2 cameras")
    if not isinstance(left, ObbDetection) or not isinstance(right, ObbDetection):
        raise ValueError("left and right must be ObbDetection values")
    if left.view_index != 0 or right.view_index != 1:
        raise ValueError("left/right detections must have view_index 0/1")
    (
        min_depth_mm,
        max_depth_mm,
        max_reprojection_error_px,
        max_ray_separation_mm,
        max_log_diagonal_ratio,
        max_vertical_center_difference,
        min_ray_angle_sine,
    ) = _validate_pair_thresholds(
        min_depth_mm,
        max_depth_mm,
        max_reprojection_error_px,
        max_ray_separation_mm,
        max_log_diagonal_ratio,
        max_vertical_center_difference,
        min_ray_angle_sine,
    )

    left_center = np.asarray(left.center, dtype=np.float64)
    right_center = np.asarray(right.center, dtype=np.float64)
    if not np.all(np.isfinite(left_center)) or not np.all(np.isfinite(right_center)):
        return None
    try:
        left_origin, left_direction = world_ray(cameras[0], left_center)
        right_origin, right_direction = world_ray(cameras[1], right_center)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    ray_values = np.concatenate(
        (left_origin, left_direction, right_origin, right_direction)
    )
    if not np.all(np.isfinite(ray_values)):
        return None
    ray_angle_sine = float(np.linalg.norm(np.cross(left_direction, right_direction)))
    if not np.isfinite(ray_angle_sine) or ray_angle_sine < min_ray_angle_sine:
        return None

    system = np.column_stack((left_direction, -right_direction))
    try:
        singular_values = np.linalg.svd(system, compute_uv=False)
        if singular_values[-1] <= 0.0 or singular_values[0] / singular_values[-1] > 1.0e6:
            return None
        parameters, _, _, _ = np.linalg.lstsq(
            system, right_origin - left_origin, rcond=None
        )
        left_closest = left_origin + left_direction * parameters[0]
        right_closest = right_origin + right_direction * parameters[1]
        point = closest_ray_midpoint(
            left_origin, left_direction, right_origin, right_direction
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    ray_separation_mm = float(np.linalg.norm(left_closest - right_closest))
    if (
        not np.all(np.isfinite(point))
        or not np.isfinite(ray_separation_mm)
        or ray_separation_mm > max_ray_separation_mm
    ):
        return None

    try:
        left_eye = np.asarray(cameras[0].world_to_eye(point), dtype=np.float64)
        right_eye = np.asarray(cameras[1].world_to_eye(point), dtype=np.float64)
        if not np.all(np.isfinite(left_eye)) or not np.all(np.isfinite(right_eye)):
            return None
        if not (
            min_depth_mm <= left_eye[2] <= max_depth_mm
            and min_depth_mm <= right_eye[2] <= max_depth_mm
        ):
            return None
        left_reprojected = np.asarray(cameras[0].eye_to_window(left_eye), dtype=np.float64)
        right_reprojected = np.asarray(cameras[1].eye_to_window(right_eye), dtype=np.float64)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    if not np.all(np.isfinite(left_reprojected)) or not np.all(
        np.isfinite(right_reprojected)
    ):
        return None
    reprojection_error_px = 0.5 * (
        float(np.linalg.norm(left_reprojected - left_center))
        + float(np.linalg.norm(right_reprojected - right_center))
    )
    if (
        not np.isfinite(reprojection_error_px)
        or reprojection_error_px > max_reprojection_error_px
    ):
        return None

    left_diagonal = float(left.diagonal)
    right_diagonal = float(right.diagonal)
    if (
        not np.isfinite(left_diagonal)
        or not np.isfinite(right_diagonal)
        or left_diagonal <= 0.0
        or right_diagonal <= 0.0
    ):
        return None
    log_diagonal_ratio = abs(math.log(left_diagonal / right_diagonal))
    if log_diagonal_ratio > max_log_diagonal_ratio:
        return None
    mean_diagonal = 0.5 * (left_diagonal + right_diagonal)
    vertical_center_difference = (
        abs(float(left_center[1] - right_center[1])) / mean_diagonal
    )
    if (
        not np.isfinite(vertical_center_difference)
        or vertical_center_difference > max_vertical_center_difference
    ):
        return None

    handedness_penalty = (
        HANDEDNESS_DISAGREEMENT_PENALTY
        if left.hand_hint != right.hand_hint
        else 0.0
    )
    cost = (
        reprojection_error_px / max_reprojection_error_px
        + ray_separation_mm / max_ray_separation_mm
        + log_diagonal_ratio / max_log_diagonal_ratio
        + vertical_center_difference / max_vertical_center_difference
        + handedness_penalty
    )
    if not np.isfinite(cost):
        return None
    return PairGeometry(
        world_point=point,
        cost=float(cost),
        reprojection_error_px=float(reprojection_error_px),
        ray_separation_mm=ray_separation_mm,
        log_diagonal_ratio=float(log_diagonal_ratio),
        vertical_center_difference=float(vertical_center_difference),
        handedness_disagreement_penalty=float(handedness_penalty),
    )


def _validate_detection_lists(detections_by_view):
    if not isinstance(detections_by_view, (list, tuple)) or len(detections_by_view) != 2:
        raise ValueError("detections_by_view must contain exactly 2 view lists")
    normalized = []
    for view_index, detections in enumerate(detections_by_view):
        if not isinstance(detections, (list, tuple)):
            raise ValueError("each detections_by_view entry must be a list")
        if len(detections) > 2:
            raise ValueError("at most 2 detections per view are supported")
        view_detections = list(detections)
        for detection in view_detections:
            if not isinstance(detection, ObbDetection):
                raise ValueError("view detections must be ObbDetection values")
            if detection.view_index != view_index:
                raise ValueError("detection view_index does not match its view list")
        normalized.append(view_detections)
    return normalized


def associate_stereo_detections(
    cameras: Sequence[CameraModel],
    detections_by_view,
    min_depth_mm: float = 100.0,
    max_depth_mm: float = 1000.0,
    **pair_thresholds
) -> Tuple[StereoObbPair, ...]:
    """Enumerate every nonconflicting matching and return the global optimum.

    Cardinality is maximized before summed geometric cost, preventing a cheap
    greedy edge from blocking two valid stereo hands.
    """
    if len(cameras) != 2:
        raise ValueError("stereo association requires exactly 2 cameras")
    left_detections, right_detections = _validate_detection_lists(detections_by_view)
    valid_pairs = []
    for left_index, left in enumerate(left_detections):
        for right_index, right in enumerate(right_detections):
            measurement = pair_geometry(
                cameras,
                left,
                right,
                min_depth_mm=min_depth_mm,
                max_depth_mm=max_depth_mm,
                **pair_thresholds
            )
            if measurement is not None:
                valid_pairs.append(
                    StereoObbPair(
                        left_index, right_index, left, right, measurement
                    )
                )

    matchings = [tuple()]
    for size in range(1, min(2, len(valid_pairs)) + 1):
        for candidate in combinations(valid_pairs, size):
            if len({pair.left_index for pair in candidate}) != size:
                continue
            if len({pair.right_index for pair in candidate}) != size:
                continue
            matchings.append(tuple(sorted(candidate, key=lambda pair: pair.left_index)))
    return min(
        matchings,
        key=lambda matching: (
            -len(matching),
            sum(pair.geometry.cost for pair in matching),
            tuple((pair.left_index, pair.right_index) for pair in matching),
        ),
    )


def _previous_wrist_points(previous_poses) -> Dict[int, np.ndarray]:
    if not isinstance(previous_poses, Mapping):
        raise ValueError("previous_poses must be a mapping")
    points = {}
    for hand_index, pose in previous_poses.items():
        if (
            isinstance(hand_index, (bool, np.bool_))
            or not isinstance(hand_index, numbers.Integral)
            or hand_index not in (0, 1)
        ):
            raise ValueError("previous_poses keys must be hand indices 0 or 1")
        try:
            wrist_xform = np.asarray(pose.wrist_xform, dtype=np.float64)
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError("previous poses must provide wrist_xform") from error
        if wrist_xform.shape != (4, 4) or not np.all(np.isfinite(wrist_xform)):
            raise ValueError("previous wrist_xform must be finite with shape (4, 4)")
        points[int(hand_index)] = wrist_xform[:3, 3].copy()
    return points


def _class_assignment_penalty(pair: StereoObbPair, hand_index: int) -> float:
    return float(pair.left.hand_hint != hand_index) + float(
        pair.right.hand_hint != hand_index
    )


def assign_hand_identities(
    pairs: Sequence[StereoObbPair],
    previous_poses,
    max_relock_distance_mm: float = 150.0,
) -> Tuple[Tuple[int, StereoObbPair], ...]:
    """Assign distinct 0/1 identities by count, temporal, geometry, then class."""
    max_relock_distance_mm = _positive_finite(
        max_relock_distance_mm, "max_relock_distance_mm"
    )
    previous = _previous_wrist_points(previous_poses)
    pairs = tuple(pairs)
    if len(pairs) > 2:
        raise ValueError("at most 2 stereo pairs are supported")

    choices = [tuple()]
    for size in range(1, len(pairs) + 1):
        for subset_indices in combinations(range(len(pairs)), size):
            subset = tuple(pairs[index] for index in subset_indices)
            for assigned_ids in permutations((0, 1), size):
                feasible = True
                for pair, hand_index in zip(subset, assigned_ids):
                    left_hint = pair.left.hand_hint
                    right_hint = pair.right.hand_hint
                    hints_match = left_hint == right_hint
                    if hand_index not in previous:
                        # A previously unseen identity needs stereo agreement;
                        # a single-view/class hint must never initialise it.
                        if not hints_match or left_hint != hand_index:
                            feasible = False
                            break
                    elif hints_match and left_hint == (1 - hand_index):
                        # Consistent evidence for the other hand cannot steal
                        # an established identity, even when spatially nearby.
                        feasible = False
                        break
                    if hand_index in previous:
                        distance = float(
                            np.linalg.norm(
                                pair.geometry.world_point - previous[hand_index]
                            )
                        )
                        if distance > max_relock_distance_mm:
                            feasible = False
                            break
                if feasible:
                    choices.append(tuple(zip(assigned_ids, subset)))

    def assignment_key(assignment):
        retained = 0
        temporal_distance = 0.0
        for hand_index, pair in assignment:
            if hand_index in previous:
                distance = float(
                    np.linalg.norm(pair.geometry.world_point - previous[hand_index])
                )
                if distance <= max_relock_distance_mm:
                    retained += 1
                    temporal_distance += distance
        return (
            -len(assignment),
            -retained,
            round(temporal_distance, TEMPORAL_DISTANCE_TIE_DECIMALS),
            sum(pair.geometry.cost for _, pair in assignment),
            sum(
                _class_assignment_penalty(pair, hand_index)
                for hand_index, pair in assignment
            ),
            tuple(
                (hand_index, pair.left_index, pair.right_index)
                for hand_index, pair in assignment
            ),
        )

    return min(choices, key=assignment_key)


class YoloStereoBootstrap:
    """Create independent one- or two-hand UmeTrack crop-camera seeds."""

    def __init__(
        self,
        output_size=(96, 96),
        margin=1.4,
        min_depth_mm=100.0,
        max_depth_mm=1000.0,
        max_reprojection_error_px=DEFAULT_MAX_REPROJECTION_ERROR_PX,
        max_ray_separation_mm=DEFAULT_MAX_RAY_SEPARATION_MM,
        max_log_diagonal_ratio=DEFAULT_MAX_LOG_DIAGONAL_RATIO,
        max_vertical_center_difference=DEFAULT_MAX_VERTICAL_CENTER_DIFFERENCE,
        min_ray_angle_sine=DEFAULT_MIN_RAY_ANGLE_SINE,
        max_relock_distance_mm=150.0,
    ):
        if (
            not isinstance(output_size, tuple)
            or len(output_size) != 2
            or any(
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, numbers.Integral)
                or value <= 0
                for value in output_size
            )
        ):
            raise ValueError("output_size must be a tuple of two positive integers")
        self.output_size = (int(output_size[0]), int(output_size[1]))
        self.margin = _positive_finite(margin, "margin")
        (
            self.min_depth_mm,
            self.max_depth_mm,
            self.max_reprojection_error_px,
            self.max_ray_separation_mm,
            self.max_log_diagonal_ratio,
            self.max_vertical_center_difference,
            self.min_ray_angle_sine,
        ) = _validate_pair_thresholds(
            min_depth_mm,
            max_depth_mm,
            max_reprojection_error_px,
            max_ray_separation_mm,
            max_log_diagonal_ratio,
            max_vertical_center_difference,
            min_ray_angle_sine,
        )
        self.max_relock_distance_mm = _positive_finite(
            max_relock_distance_mm, "max_relock_distance_mm"
        )
        self.last_failures = {}

    def seed(self, input_frame, detections_by_view, previous_poses):
        try:
            views = input_frame.views
        except AttributeError as error:
            raise ValueError("input_frame must provide exactly 2 views") from error
        if not isinstance(views, (list, tuple)) or len(views) != 2:
            raise ValueError("input_frame must provide exactly 2 views")
        normalized_detections = _validate_detection_lists(detections_by_view)
        cameras = []
        for view in views:
            try:
                cameras.append(view.camera)
                _finite_real(view.camera_angle, "camera_angle")
            except AttributeError as error:
                raise ValueError("each input view must provide camera and camera_angle") from error

        pairs = associate_stereo_detections(
            cameras,
            normalized_detections,
            min_depth_mm=self.min_depth_mm,
            max_depth_mm=self.max_depth_mm,
            max_reprojection_error_px=self.max_reprojection_error_px,
            max_ray_separation_mm=self.max_ray_separation_mm,
            max_log_diagonal_ratio=self.max_log_diagonal_ratio,
            max_vertical_center_difference=self.max_vertical_center_difference,
            min_ray_angle_sine=self.min_ray_angle_sine,
        )
        assignments = assign_hand_identities(
            pairs, previous_poses, self.max_relock_distance_mm
        )
        seeds = {}
        self.last_failures = {}
        for hand_index, pair in assignments:
            detections = {0: pair.left, 1: pair.right}
            crop_cameras = {}
            try:
                for view_index in (0, 1):
                    crop_cameras[view_index] = crop_camera_from_obb(
                        cameras[view_index],
                        detections[view_index].corners,
                        self.output_size,
                        hand_index,
                        views[view_index].camera_angle,
                        margin=self.margin,
                    )
            except Exception as error:
                # Crop generation is candidate-local.  Record any failure so a
                # malformed OBB or camera implementation cannot suppress the
                # other independently valid hand.
                self.last_failures[(pair.left_index, pair.right_index)] = str(error)
                continue
            seeds[hand_index] = YoloHandSeed(
                hand_index=hand_index,
                crop_cameras=crop_cameras,
                detections=detections,
                association_score=pair.geometry.cost,
            )
        return seeds
