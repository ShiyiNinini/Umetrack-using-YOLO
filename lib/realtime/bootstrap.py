"""Automatic hand bootstrap for UmeTrack using MediaPipe detections.

Supports both hands at once: detections are paired across the stereo views by
MediaPipe handedness label, then each pair is triangulated independently.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from lib.realtime.geometry import coarse_wrist_pose, triangulate_landmarks
from lib.tracker.tracker import InputFrame
from lib.tracker.tracking_result import SingleHandPose


LEFT_HAND = 0
RIGHT_HAND = 1


@dataclass(frozen=True)
class HandDetection:
    pixels: np.ndarray
    handedness: str
    score: float


class MediaPipeTasksDetector:
    """Lazy MediaPipe Tasks wrapper so UmeTrack can still run without it."""

    def __init__(
        self,
        model_path: str,
        num_hands: int = 2,
        enhance_contrast: bool = True,
        min_detection_confidence: float = 0.3,
        min_presence_confidence: float = 0.3,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as error:
            raise RuntimeError(
                "MediaPipe bootstrap requires mediapipe in the umetrack environment"
            ) from error
        self._mp = mp
        # T265 fisheye images are dark (mean ~30/255); CLAHE markedly improves
        # MediaPipe's detection rate. UmeTrack still receives the raw frames.
        self._clahe = (
            cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            if enhance_contrast
            else None
        )
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=num_hands,
            # Downstream stereo gates (triangulation + reprojection error)
            # reject false positives, so recall is worth more than precision.
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def detect(self, image: np.ndarray) -> List[HandDetection]:
        if image.ndim == 2:
            if self._clahe is not None:
                image = self._clahe.apply(image)
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # MediaPipe's handedness convention assumes mirrored (selfie) input;
        # mirror the camera image so labels mean the person's physical hands,
        # then mirror the landmark x coordinates back.
        rgb = cv2.flip(rgb, 1)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        height, width = image.shape[:2]
        detections = []
        for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):
            pixels = np.array(
                [
                    [width - landmark.x * width, landmark.y * height]
                    for landmark in hand_landmarks
                ],
                dtype=np.float64,
            )
            category = None
            if hand_idx < len(result.handedness) and result.handedness[hand_idx]:
                category = result.handedness[hand_idx][0]
            handedness = category.category_name if category is not None else "Left"
            score = float(category.score) if category is not None else 0.0
            detections.append(HandDetection(pixels, handedness, score))
        return detections


def _as_detections(result) -> List[HandDetection]:
    """Normalize detector output: None, a single detection, or a list."""
    if result is None:
        return []
    if isinstance(result, HandDetection):
        return [result]
    return list(result)


def _hand_index_for_label(label: str) -> int:
    return LEFT_HAND if label == "left" else RIGHT_HAND


def _best_matching(num_left: int, num_right: int, candidates) -> List[tuple]:
    """Disjoint cross-view pairs maximizing (pair count, lowest total error).

    At most two detections per view, so exhaustive search is trivial.
    """
    pair_keys = list(candidates)
    best_pairs: List[tuple] = []
    best_score = (0, 0.0)

    def extend(start, used_left, used_right, chosen, total_error):
        nonlocal best_pairs, best_score
        score = (len(chosen), -total_error)
        if score > best_score:
            best_score = score
            best_pairs = list(chosen)
        for index in range(start, len(pair_keys)):
            left_idx, right_idx = pair_keys[index]
            if left_idx in used_left or right_idx in used_right:
                continue
            chosen.append((left_idx, right_idx))
            extend(
                index + 1,
                used_left | {left_idx},
                used_right | {right_idx},
                chosen,
                total_error + candidates[(left_idx, right_idx)][1],
            )
            chosen.pop()

    extend(0, set(), set(), [], 0.0)
    return best_pairs


def confirmed_hand_indices(
    tracked: Dict[int, SingleHandPose],
    view_detections: Sequence[Sequence[HandDetection]],
    cameras: Sequence,
    radius_px: float = 120.0,
) -> Set[int]:
    """Tracked hands with a 2D detection near their projected wrist in any view.

    Full stereo triangulation is a high bar for mere liveness checking: on dark
    fisheye images MediaPipe often finds the hand in only one view. Presence in
    a single view is enough evidence that the tracked hand is still there.
    """
    return set(
        confirmed_hand_view_counts(
            tracked, view_detections, cameras, radius_px=radius_px
        )
    )


def confirmed_hand_view_counts(
    tracked: Dict[int, SingleHandPose],
    view_detections: Sequence[Sequence[HandDetection]],
    cameras: Sequence,
    radius_px: float = 120.0,
) -> Dict[int, int]:
    """Count distinct camera views that exclusively confirm each tracked hand."""
    candidates = []
    for hand_idx, pose in tracked.items():
        wrist_world = np.asarray(pose.wrist_xform, dtype=np.float64)[:3, 3]
        for view_idx, (camera, detections) in enumerate(zip(cameras, view_detections)):
            wrist_eye = camera.world_to_eye(wrist_world)
            if wrist_eye[2] <= 0:
                continue
            wrist_pixel = np.asarray(camera.eye_to_window(wrist_eye), dtype=np.float64)
            for det_idx, detection in enumerate(detections):
                distance = float(
                    np.linalg.norm(np.asarray(detection.pixels[0]) - wrist_pixel)
                )
                if distance <= radius_px:
                    candidates.append((distance, hand_idx, view_idx, det_idx))

    # Greedy exclusive matching: each detection may confirm only its nearest
    # tracked hand, so two tracks collapsed onto one physical hand cannot both
    # stay alive off a single detection.
    confirmed_per_view: Set[Tuple[int, int]] = set()
    used_detections: Set[Tuple[int, int]] = set()
    for distance, hand_idx, view_idx, det_idx in sorted(candidates):
        if (
            (hand_idx, view_idx) in confirmed_per_view
            or (view_idx, det_idx) in used_detections
        ):
            continue
        confirmed_per_view.add((hand_idx, view_idx))
        used_detections.add((view_idx, det_idx))
    counts: Dict[int, int] = {}
    for hand_idx, _view_idx in confirmed_per_view:
        counts[hand_idx] = counts.get(hand_idx, 0) + 1
    return counts


class MediaPipeStereoBootstrapDetector:
    def __init__(
        self,
        detector,
        hand: str = "auto",
        min_valid_landmarks: int = 8,
        min_depth_mm: float = 100.0,
        max_depth_mm: float = 1000.0,
        max_reprojection_error_px: float = 8.0,
        rectifiers: Optional[Sequence] = None,
        min_hand_separation_mm: float = 80.0,
        stale_view_max_age: int = 6,
    ) -> None:
        hand = hand.lower()
        if hand not in {"auto", "left", "right"}:
            raise ValueError("hand must be auto, left, or right")
        if rectifiers is not None and len(rectifiers) != 2:
            raise ValueError("rectifiers must provide one rectifier per view")
        self.detector = detector
        self.hand = hand
        self.rectifiers = rectifiers
        self.min_hand_separation_mm = min_hand_separation_mm
        self.stale_view_max_age = stale_view_max_age
        self._view_cache = [None, None]
        self.min_valid_landmarks = min_valid_landmarks
        self.min_depth_mm = min_depth_mm
        self.max_depth_mm = max_depth_mm
        self.max_reprojection_error_px = max_reprojection_error_px
        self.last_view_detection_counts: Optional[Tuple[int, int]] = None
        self.last_reprojection_errors_px: Dict[int, float] = {}

    def close(self) -> None:
        close = getattr(self.detector, "close", None)
        if close is not None:
            close()

    def _detect_view(
        self,
        image,
        view_index: int,
        camera=None,
        known_landmarks: Optional[Dict[int, np.ndarray]] = None,
    ) -> List[HandDetection]:
        rectifier = self.rectifiers[view_index] if self.rectifiers else None
        detect_image = rectifier.rectify(image) if rectifier is not None else image
        detections = _as_detections(self.detector.detect(detect_image))
        if known_landmarks and len(detections) < 2:
            # MediaPipe's attention goes to the most salient hand; masking the
            # hand we already track forces its detection budget onto the
            # missing one.
            masked = self._mask_known_hands(
                detect_image, rectifier, camera, known_landmarks
            )
            if masked is not None:
                detections = detections + _as_detections(
                    self.detector.detect(masked)
                )
        if rectifier is None:
            return detections
        # Landmarks come back in rectified pinhole pixels; convert them to the
        # original fisheye pixels expected by triangulation and verification.
        return [
            HandDetection(
                pixels=rectifier.pixels_to_fisheye(detection.pixels),
                handedness=detection.handedness,
                score=detection.score,
            )
            for detection in detections
        ]

    def _mask_known_hands(self, detect_image, rectifier, camera, known_landmarks):
        detect_camera = rectifier.pinhole if rectifier is not None else camera
        if detect_camera is None:
            return None
        masked = None
        fill = int(detect_image.mean())
        for landmarks_world in known_landmarks.values():
            eye = np.asarray(
                detect_camera.world_to_eye(np.asarray(landmarks_world)),
                dtype=np.float64,
            )
            eye = eye[eye[:, 2] > 0]
            if len(eye) == 0:
                continue
            pixels = np.asarray(detect_camera.eye_to_window(eye), dtype=np.float64)
            center = pixels.mean(axis=0)
            radius = float(np.linalg.norm(pixels - center, axis=1).max()) * 1.4 + 20.0
            if masked is None:
                masked = detect_image.copy()
            cv2.circle(
                masked,
                (int(round(center[0])), int(round(center[1]))),
                int(round(radius)),
                fill,
                -1,
            )
        return masked

    def detect(
        self,
        input_frame: InputFrame,
        frame_index: Optional[int] = None,
        known_hand_landmarks: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[int, SingleHandPose]:
        if len(input_frame.views) != 2:
            raise ValueError("MediaPipe stereo bootstrap requires exactly two views")
        left_view = self._detect_view(
            input_frame.views[0].image,
            0,
            camera=input_frame.views[0].camera,
            known_landmarks=known_hand_landmarks,
        )
        right_view = self._detect_view(
            input_frame.views[1].image,
            1,
            camera=input_frame.views[1].camera,
            known_landmarks=known_hand_landmarks,
        )
        self.last_view_detection_counts = (len(left_view), len(right_view))
        self.last_reprojection_errors_px = {}
        self.last_view_detections = [left_view, right_view]
        left_view, right_view = self._substitute_stale_views(
            [left_view, right_view], frame_index
        )
        if not left_view or not right_view:
            return {}

        if self.hand != "auto":
            poses = {}
            forced_idx = LEFT_HAND if self.hand == "left" else RIGHT_HAND
            best_left = max(left_view, key=lambda d: d.score)
            best_right = max(right_view, key=lambda d: d.score)
            triangulated = self._triangulate(input_frame, best_left, best_right)
            if triangulated is not None:
                points, error = triangulated
                poses[forced_idx] = SingleHandPose(
                    joint_angles=np.zeros(20, dtype=np.float32),
                    wrist_xform=coarse_wrist_pose(points, hand_index=forced_idx),
                    hand_confidence=float(min(best_left.score, best_right.score)),
                )
                self.last_reprojection_errors_px[forced_idx] = float(error)
            return poses
        return self._drop_duplicate_hand(
            self._detect_auto(input_frame, left_view, right_view)
        )

    def _substitute_stale_views(self, views, frame_index):
        """Fill an empty view with its recent detections so one-view dropouts
        do not block pairing.

        MediaPipe frequently sees the hand in only one view per frame. A
        detection from a few frames ago still triangulates correctly for a
        slow-moving hand, and the reprojection-error gate rejects the pair
        when the hand actually moved.
        """
        if frame_index is None or self.stale_view_max_age <= 0:
            return views
        for view_idx in (0, 1):
            if views[view_idx]:
                self._view_cache[view_idx] = (frame_index, views[view_idx])
            elif self._view_cache[view_idx] is not None:
                cached_frame, cached = self._view_cache[view_idx]
                if frame_index - cached_frame <= self.stale_view_max_age:
                    views[view_idx] = cached
        return views

    def _detect_auto(
        self,
        input_frame: InputFrame,
        left_view: List[HandDetection],
        right_view: List[HandDetection],
    ) -> Dict[int, SingleHandPose]:
        """Pair detections across views by stereo geometry, not by label.

        MediaPipe handedness labels are unreliable on these images, so pairs
        are formed by triangulation consistency; the labels only vote on which
        UmeTrack hand index a confirmed pair belongs to.
        """
        candidates = {}
        for left_idx, left in enumerate(left_view):
            for right_idx, right in enumerate(right_view):
                triangulated = self._triangulate(input_frame, left, right)
                if triangulated is not None:
                    candidates[(left_idx, right_idx)] = triangulated

        # Pick the matching with the most pairs, then the lowest total error.
        # Greedy-by-error is unsafe here: with two hands at similar height, a
        # cross-view mismatch can triangulate cleanly (a stereo "ghost") and
        # steal both detections from the two genuine pairs.
        best_matching = _best_matching(
            len(left_view), len(right_view), candidates
        )
        poses: Dict[int, SingleHandPose] = {}
        for left_idx, right_idx in best_matching:
            points, error = candidates[(left_idx, right_idx)]
            left, right = left_view[left_idx], right_view[right_idx]
            label = (
                left.handedness if left.score >= right.score else right.handedness
            )
            hand_idx = _hand_index_for_label(label.lower())
            if hand_idx in poses:
                hand_idx = 1 - hand_idx
                if hand_idx in poses:
                    continue
            poses[hand_idx] = SingleHandPose(
                joint_angles=np.zeros(20, dtype=np.float32),
                wrist_xform=coarse_wrist_pose(points, hand_index=hand_idx),
                hand_confidence=float(min(left.score, right.score)),
            )
            self.last_reprojection_errors_px[hand_idx] = float(error)
        return poses

    def _drop_duplicate_hand(
        self, poses: Dict[int, SingleHandPose]
    ) -> Dict[int, SingleHandPose]:
        # MediaPipe regularly reports one physical hand twice, once per
        # handedness label. Two wrists this close cannot be two real hands.
        if len(poses) == 2:
            separation = float(
                np.linalg.norm(
                    poses[LEFT_HAND].wrist_xform[:3, 3]
                    - poses[RIGHT_HAND].wrist_xform[:3, 3]
                )
            )
            if separation < self.min_hand_separation_mm:
                keep = max(poses, key=lambda idx: poses[idx].hand_confidence)
                for hand_idx in tuple(self.last_reprojection_errors_px):
                    if hand_idx != keep:
                        del self.last_reprojection_errors_px[hand_idx]
                return {keep: poses[keep]}
        return poses

    def _triangulate(
        self,
        input_frame: InputFrame,
        left: HandDetection,
        right: HandDetection,
    ):
        """Triangulate one cross-view detection pair; None if inconsistent."""
        if left.pixels.shape != (21, 2) or right.pixels.shape != (21, 2):
            return None
        triangulated = triangulate_landmarks(
            [view.camera for view in input_frame.views],
            left.pixels,
            right.pixels,
            min_depth_mm=self.min_depth_mm,
            max_depth_mm=self.max_depth_mm,
            max_reprojection_error_px=self.max_reprojection_error_px,
        )
        if triangulated.valid_count < self.min_valid_landmarks:
            return None
        if not np.all(triangulated.valid[[0, 5, 9, 17]]):
            return None
        return triangulated.points_world, triangulated.median_reprojection_error_px
