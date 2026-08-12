"""Stereo pairing and UmeTrack crop bootstrap from palm detections."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.common.crop import gen_crop_parameters_from_points
from lib.realtime.geometry import triangulate_landmarks
from lib.realtime.palm import PalmDetection
from lib.tracker.tracker import InputFrame
from lib.tracker.tracking_result import SingleHandPose


LEFT_HAND = 0
RIGHT_HAND = 1


@dataclass(frozen=True)
class StereoPalmPair:
    left: PalmDetection
    right: PalmDetection
    points_world: np.ndarray
    valid: np.ndarray
    reprojection_error_px: float

    @property
    def score(self) -> float:
        return float(min(self.left.score, self.right.score))


@dataclass(frozen=True)
class PalmTrackMetadata:
    score: float
    matched_views: int
    reprojection_error_px: float
    roi_source: str = "palm"


def expand_palm_points(points_world: np.ndarray, scale: float = 2.0) -> np.ndarray:
    points_world = np.asarray(points_world, dtype=np.float64)
    if points_world.ndim != 2 or points_world.shape[1] != 3:
        raise ValueError("Palm points must have shape (N, 3)")
    if scale <= 0.0:
        raise ValueError("Palm ROI scale must be positive")
    center = points_world.mean(axis=0)
    return center + (points_world - center) * scale


def coarse_wrist_pose_from_palm(
    points_world: np.ndarray, valid: np.ndarray, hand_index: int
) -> np.ndarray:
    """Build UmeTrack's coarse wrist frame from the seven palm keypoints."""
    points_world = np.asarray(points_world, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if points_world.shape != (7, 3) or valid.shape != (7,):
        raise ValueError("Expected seven palm keypoints and a seven-value mask")
    if not valid[0] or valid.sum() < 4:
        raise ValueError("Wrist and at least three other palm points are required")
    palm_points = points_world[valid & (np.arange(7) != 0)]
    wrist = points_world[0]
    x_axis = palm_points.mean(axis=0) - wrist
    x_axis /= np.linalg.norm(x_axis)
    if valid[1] and valid[5]:
        z_hint = points_world[1] - points_world[5]
    else:
        centered = palm_points - palm_points.mean(axis=0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        z_hint = axes[0]
    y_axis = np.cross(z_hint, x_axis)
    y_norm = np.linalg.norm(y_axis)
    if y_norm < 1e-6:
        raise ValueError("Palm keypoints do not define a stable wrist orientation")
    y_axis /= y_norm
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    wrist_xform = np.eye(4, dtype=np.float32)
    wrist_xform[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    if hand_index == RIGHT_HAND:
        wrist_xform[:3, 0] *= -1.0
    wrist_xform[:3, 3] = wrist
    return wrist_xform


def _best_stereo_matching(candidates: Dict[Tuple[int, int], StereoPalmPair]):
    keys = list(candidates)
    best_pairs = []
    best_score = (0, 0.0)

    def extend(start, used_left, used_right, chosen, total_error):
        nonlocal best_pairs, best_score
        score = (len(chosen), -total_error)
        if score > best_score:
            best_score = score
            best_pairs = list(chosen)
        for candidate_index in range(start, len(keys)):
            left_index, right_index = keys[candidate_index]
            if left_index in used_left or right_index in used_right:
                continue
            chosen.append((left_index, right_index))
            extend(
                candidate_index + 1,
                used_left | {left_index},
                used_right | {right_index},
                chosen,
                total_error
                + candidates[(left_index, right_index)].reprojection_error_px,
            )
            chosen.pop()

    extend(0, set(), set(), [], 0.0)
    return best_pairs


class PalmStereoBootstrapDetector:
    """Turn per-view palm boxes into stereo UmeTrack bootstrap poses and ROIs."""

    def __init__(
        self,
        detector,
        hand: str = "auto",
        rectifiers: Optional[Sequence] = None,
        roi_scale: float = 2.0,
        max_reprojection_error_px: float = 12.0,
        min_depth_mm: float = 100.0,
        max_depth_mm: float = 1000.0,
        min_valid_keypoints: int = 4,
        min_hand_separation_mm: float = 80.0,
        crop_image_size: Tuple[int, int] = (96, 96),
    ) -> None:
        hand = hand.lower()
        if hand not in {"auto", "left", "right"}:
            raise ValueError("hand must be auto, left, or right")
        if rectifiers is not None and len(rectifiers) != 2:
            raise ValueError("rectifiers must contain two views")
        self.detector = detector
        self.hand = hand
        self.rectifiers = rectifiers
        self.roi_scale = float(roi_scale)
        self.max_reprojection_error_px = float(max_reprojection_error_px)
        self.min_depth_mm = float(min_depth_mm)
        self.max_depth_mm = float(max_depth_mm)
        self.min_valid_keypoints = int(min_valid_keypoints)
        self.min_hand_separation_mm = float(min_hand_separation_mm)
        self.crop_image_size = tuple(int(value) for value in crop_image_size)
        self.last_view_detection_counts: Optional[Tuple[int, int]] = None
        self.last_view_detections: List[List[PalmDetection]] = [[], []]
        self.last_reprojection_errors_px: Dict[int, float] = {}
        self.last_crop_cameras: Dict[int, Dict] = {}
        self.last_metadata: Dict[int, PalmTrackMetadata] = {}
        self.last_roi_boxes: Dict[int, Dict[int, np.ndarray]] = {}

    def close(self) -> None:
        close = getattr(self.detector, "close", None)
        if close is not None:
            close()

    def _detect_view(self, input_frame: InputFrame, view_index: int):
        view = input_frame.views[view_index]
        rectifier = self.rectifiers[view_index] if self.rectifiers else None
        detect_image = rectifier.rectify(view.image) if rectifier is not None else view.image
        detections = list(self.detector.detect(detect_image) or [])
        if rectifier is None:
            return detections
        converted = []
        for detection in detections:
            keypoints = rectifier.pixels_to_fisheye(detection.keypoints)
            x0, y0, x1, y1 = detection.bbox
            corners = np.array(
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64
            )
            corners = rectifier.pixels_to_fisheye(corners)
            converted.append(
                PalmDetection(
                    bbox=np.concatenate(
                        (corners.min(axis=0), corners.max(axis=0))
                    ),
                    keypoints=keypoints,
                    score=detection.score,
                )
            )
        return converted

    def _pair(
        self,
        input_frame: InputFrame,
        left: PalmDetection,
        right: PalmDetection,
    ) -> Optional[StereoPalmPair]:
        if left.keypoints.shape != (7, 2) or right.keypoints.shape != (7, 2):
            return None
        triangulated = triangulate_landmarks(
            [view.camera for view in input_frame.views],
            left.keypoints,
            right.keypoints,
            min_depth_mm=self.min_depth_mm,
            max_depth_mm=self.max_depth_mm,
            max_reprojection_error_px=self.max_reprojection_error_px,
        )
        if (
            triangulated.valid_count < self.min_valid_keypoints
            or not triangulated.valid[0]
        ):
            return None
        return StereoPalmPair(
            left=left,
            right=right,
            points_world=triangulated.points_world,
            valid=triangulated.valid,
            reprojection_error_px=triangulated.median_reprojection_error_px,
        )

    def _assign_indices(
        self,
        pairs: List[StereoPalmPair],
        known_hand_poses: Optional[Dict[int, SingleHandPose]],
    ) -> Dict[int, StereoPalmPair]:
        known_hand_poses = known_hand_poses or {}
        assigned: Dict[int, StereoPalmPair] = {}
        unused = list(pairs)
        distance_candidates = []
        for pair_index, pair in enumerate(pairs):
            wrist = pair.points_world[0]
            for hand_index, pose in known_hand_poses.items():
                previous_wrist = np.asarray(pose.wrist_xform)[:3, 3]
                distance_candidates.append(
                    (float(np.linalg.norm(wrist - previous_wrist)), hand_index, pair_index)
                )
        used_pairs = set()
        for distance, hand_index, pair_index in sorted(distance_candidates):
            if (
                distance > 150.0
                or hand_index in assigned
                or pair_index in used_pairs
            ):
                continue
            assigned[hand_index] = pairs[pair_index]
            used_pairs.add(pair_index)
        unused = [
            pair for pair_index, pair in enumerate(pairs) if pair_index not in used_pairs
        ]
        missing_indices = [
            index
            for index in (LEFT_HAND, RIGHT_HAND)
            if index not in known_hand_poses and index not in assigned
        ]
        available_indices = missing_indices or [
            index for index in (LEFT_HAND, RIGHT_HAND) if index not in assigned
        ]
        # Unmirrored left camera: image right is the user's left hand/index 0.
        for pair in sorted(unused, key=lambda item: item.left.center[0], reverse=True):
            if not available_indices:
                break
            if LEFT_HAND in available_indices:
                hand_index = LEFT_HAND
            else:
                hand_index = available_indices[0]
            assigned[hand_index] = pair
            available_indices.remove(hand_index)
        return assigned

    def _crop_cameras(
        self, input_frame: InputFrame, pair: StereoPalmPair, hand_index: int
    ) -> Dict:
        valid_points = pair.points_world[pair.valid]
        expanded = expand_palm_points(valid_points, self.roi_scale)
        crops = {}
        for view_index, view in enumerate(input_frame.views):
            try:
                crops[view_index] = gen_crop_parameters_from_points(
                    view.camera,
                    expanded,
                    self.crop_image_size,
                    mirror_img_x=hand_index == RIGHT_HAND,
                    camera_angle=view.camera_angle,
                    focal_multiplier=0.95,
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
        return crops

    def _expanded_box(self, detection: PalmDetection) -> np.ndarray:
        center = detection.center
        half_size = 0.5 * (detection.bbox[2:] - detection.bbox[:2])
        return np.concatenate(
            (center - half_size * self.roi_scale, center + half_size * self.roi_scale)
        )

    def detect(
        self,
        input_frame: InputFrame,
        frame_index: Optional[int] = None,
        known_hand_landmarks=None,
        known_hand_poses: Optional[Dict[int, SingleHandPose]] = None,
    ) -> Dict[int, SingleHandPose]:
        if len(input_frame.views) != 2:
            raise ValueError("Palm stereo bootstrap requires exactly two views")
        left = self._detect_view(input_frame, 0)
        right = self._detect_view(input_frame, 1)
        self.last_view_detections = [left, right]
        self.last_view_detection_counts = (len(left), len(right))
        self.last_reprojection_errors_px = {}
        self.last_crop_cameras = {}
        self.last_metadata = {}
        self.last_roi_boxes = {}
        candidates = {}
        for left_index, left_detection in enumerate(left):
            for right_index, right_detection in enumerate(right):
                pair = self._pair(input_frame, left_detection, right_detection)
                if pair is not None:
                    candidates[(left_index, right_index)] = pair
        matching = _best_stereo_matching(candidates)
        pairs = [candidates[key] for key in matching]
        if self.hand == "auto":
            if not known_hand_poses and len(pairs) != 2:
                return {}
            assigned = self._assign_indices(pairs, known_hand_poses)
            if len(assigned) == 2:
                wrists = [pair.points_world[0] for pair in assigned.values()]
                if np.linalg.norm(wrists[0] - wrists[1]) < self.min_hand_separation_mm:
                    return {}
        else:
            if not pairs:
                return {}
            hand_index = LEFT_HAND if self.hand == "left" else RIGHT_HAND
            assigned = {
                hand_index: max(pairs, key=lambda pair: pair.score)
            }
        poses = {}
        for hand_index, pair in assigned.items():
            try:
                wrist_xform = coarse_wrist_pose_from_palm(
                    pair.points_world, pair.valid, hand_index
                )
            except ValueError:
                continue
            crops = self._crop_cameras(input_frame, pair, hand_index)
            if len(crops) < 2:
                continue
            poses[hand_index] = SingleHandPose(
                joint_angles=np.zeros(20, dtype=np.float32),
                wrist_xform=wrist_xform,
                hand_confidence=pair.score,
            )
            self.last_crop_cameras[hand_index] = crops
            self.last_reprojection_errors_px[hand_index] = (
                pair.reprojection_error_px
            )
            self.last_metadata[hand_index] = PalmTrackMetadata(
                score=pair.score,
                matched_views=2,
                reprojection_error_px=pair.reprojection_error_px,
            )
            self.last_roi_boxes[hand_index] = {
                0: self._expanded_box(pair.left),
                1: self._expanded_box(pair.right),
            }
        return poses
