"""Automatic single-hand bootstrap for UmeTrack using MediaPipe detections."""

from dataclasses import dataclass
from typing import Dict, Optional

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

    def __init__(self, model_path: str) -> None:
        try:
            import mediapipe as mp
        except ImportError as error:
            raise RuntimeError(
                "MediaPipe bootstrap requires mediapipe in the umetrack environment"
            ) from error
        self._mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def detect(self, image: np.ndarray) -> Optional[HandDetection]:
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.hand_landmarks:
            return None
        height, width = image.shape[:2]
        pixels = np.array(
            [[landmark.x * width, landmark.y * height] for landmark in result.hand_landmarks[0]],
            dtype=np.float64,
        )
        category = result.handedness[0][0] if result.handedness else None
        handedness = category.category_name if category is not None else "Left"
        score = float(category.score) if category is not None else 0.0
        return HandDetection(pixels, handedness, score)


class MediaPipeStereoBootstrapDetector:
    def __init__(
        self,
        detector,
        hand: str = "auto",
        min_valid_landmarks: int = 8,
        min_depth_mm: float = 100.0,
        max_depth_mm: float = 1000.0,
        max_reprojection_error_px: float = 8.0,
    ) -> None:
        hand = hand.lower()
        if hand not in {"auto", "left", "right"}:
            raise ValueError("hand must be auto, left, or right")
        self.detector = detector
        self.hand = hand
        self.min_valid_landmarks = min_valid_landmarks
        self.min_depth_mm = min_depth_mm
        self.max_depth_mm = max_depth_mm
        self.max_reprojection_error_px = max_reprojection_error_px

    def close(self) -> None:
        close = getattr(self.detector, "close", None)
        if close is not None:
            close()

    def _hand_index(self, detection: HandDetection) -> int:
        if self.hand == "left":
            return LEFT_HAND
        if self.hand == "right":
            return RIGHT_HAND
        return LEFT_HAND if detection.handedness.lower() == "left" else RIGHT_HAND

    def detect(self, input_frame: InputFrame) -> Dict[int, SingleHandPose]:
        if len(input_frame.views) != 2:
            raise ValueError("MediaPipe stereo bootstrap requires exactly two views")
        left = self.detector.detect(input_frame.views[0].image)
        right = self.detector.detect(input_frame.views[1].image)
        if left is None or right is None:
            return {}
        if self.hand == "auto" and left.handedness.lower() != right.handedness.lower():
            return {}
        if left.pixels.shape != (21, 2) or right.pixels.shape != (21, 2):
            return {}
        triangulated = triangulate_landmarks(
            [view.camera for view in input_frame.views],
            left.pixels,
            right.pixels,
            min_depth_mm=self.min_depth_mm,
            max_depth_mm=self.max_depth_mm,
            max_reprojection_error_px=self.max_reprojection_error_px,
        )
        if triangulated.valid_count < self.min_valid_landmarks:
            return {}
        if not np.all(triangulated.valid[[0, 5, 9, 17]]):
            return {}
        hand_index = self._hand_index(left)
        wrist_xform = coarse_wrist_pose(
            triangulated.points_world, hand_index=hand_index
        )
        return {
            hand_index: SingleHandPose(
                joint_angles=np.zeros(20, dtype=np.float32),
                wrist_xform=wrist_xform,
                hand_confidence=float(min(left.score, right.score)),
            )
        }
