#!/usr/bin/env python3
"""Realtime stereo-camera adapter for the UmeTrack baseline.

This file intentionally lives beside the upstream demo scripts, but it does not
modify the official UmeTrack model or tracker code. It provides a thin runtime
adapter:

    synced left/right frames -> UmeTrack InputFrame -> HandTracker -> 3D pose

The first version uses OpenCV camera indices for capture and a JSON calibration
file. Hand bootstrap/relocalization is deliberately isolated behind a small
interface because the best detector depends on the available hardware and
runtime dependencies. Use ``--self-test`` to verify the adapter without a real
camera.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from lib.common.camera import (
    CameraModel,
    Fisheye62CameraModel,
    PinholePlaneCameraModel,
)
from lib.models.model_loader import load_pretrained_model
from lib.realtime.bootstrap import (
    MediaPipeStereoBootstrapDetector,
    MediaPipeTasksDetector,
)
from lib.realtime.calibration import (
    RealSenseStereoCalibration,
    calibration_from_realsense_profiles,
    format_calibration_summary,
)
from lib.realtime.capture import LatestFrameCapture
from lib.realtime.overlay import draw_landmarks, project_landmarks
from lib.realtime.state import TrackingMode, TrackingStateMachine
from lib.tracker.perspective_crop import landmarks_from_hand_pose
from lib.tracker.tracker import HandTracker, HandTrackerOpts, InputFrame, ViewData
from lib.tracker.tracking_result import SingleHandPose, TrackingResult
from lib.tracker.video_pose_data import _load_json, load_hand_model_from_dict


LEFT_HAND = 0
RIGHT_HAND = 1


@dataclass(frozen=True)
class StereoFrame:
    left: np.ndarray
    right: np.ndarray
    left_time: float
    right_time: float

    @property
    def timestamp_delta_ms(self) -> float:
        return abs(self.left_time - self.right_time) * 1000.0


class BootstrapDetector:
    """Detector contract for UmeTrack crop initialization.

    The detector returns a coarse UmeTrack-like pose only for crop generation.
    It does not need to be perfect; after initialization, HandTracker's temporal
    memory can continue from the previous UmeTrack output.
    """

    def detect(self, input_frame: InputFrame) -> Dict[int, SingleHandPose]:
        raise NotImplementedError


class ManualBootstrapDetector(BootstrapDetector):
    """Simple fixed-pose bootstrap for smoke testing a calibrated live stream.

    This is not a real hand detector. It gives UmeTrack a neutral wrist pose at
    a configurable position in front of the stereo rig so the rest of the
    realtime pipeline can be tested before MediaPipe/stereo triangulation is
    plugged in.
    """

    def __init__(self, hand: str = "left", z_mm: float = 450.0) -> None:
        hand = hand.lower()
        if hand not in {"left", "right"}:
            raise ValueError("--bootstrap-hand must be 'left' or 'right'")
        self._hand_idx = LEFT_HAND if hand == "left" else RIGHT_HAND
        self._z_mm = float(z_mm)

    def detect(self, input_frame: InputFrame) -> Dict[int, SingleHandPose]:
        wrist_xform = np.eye(4, dtype=np.float32)
        wrist_xform[:3, 3] = np.array([0.0, 0.0, self._z_mm], dtype=np.float32)
        return {
            self._hand_idx: SingleHandPose(
                joint_angles=np.zeros(20, dtype=np.float32),
                wrist_xform=wrist_xform,
                hand_confidence=1.0,
            )
        }


class OpenCVStereoCapture:
    def __init__(
        self,
        left_camera: int,
        right_camera: int,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self._left = cv2.VideoCapture(left_camera)
        self._right = cv2.VideoCapture(right_camera)
        if not self._left.isOpened():
            raise RuntimeError(f"Could not open left camera index {left_camera}")
        if not self._right.isOpened():
            raise RuntimeError(f"Could not open right camera index {right_camera}")

        for capture in (self._left, self._right):
            if width is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height is not None:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def close(self) -> None:
        self._left.release()
        self._right.release()

    def frames(self) -> Iterator[StereoFrame]:
        while True:
            left_ok, left_bgr = self._left.read()
            left_time = time.perf_counter()
            right_ok, right_bgr = self._right.read()
            right_time = time.perf_counter()
            if not left_ok or not right_ok:
                raise RuntimeError("Failed to read synchronized stereo frames")
            yield StereoFrame(
                left=_to_gray(left_bgr),
                right=_to_gray(right_bgr),
                left_time=left_time,
                right_time=right_time,
            )


class OpenCVSingleCapture:
    def __init__(
        self,
        camera: int,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self._camera = camera
        self._capture = cv2.VideoCapture(camera)
        if not self._capture.isOpened():
            raise RuntimeError(
                f"Could not open camera index {camera}. On macOS, check "
                "System Settings > Privacy & Security > Camera and allow "
                "Terminal/iTerm or the app running this command."
            )

        if width is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def close(self) -> None:
        self._capture.release()

    def frames(self) -> Iterator[Tuple[np.ndarray, float]]:
        while True:
            ok, image = self._capture.read()
            timestamp = time.perf_counter()
            if not ok:
                raise RuntimeError(f"Failed to read frame from camera {self._camera}")
            yield image, timestamp


def configure_realsense_python_path() -> Optional[str]:
    """Add a locally built librealsense Python binding path when available."""
    candidates = [
        os.environ.get("REALSENSE_PYTHON_PATH"),
        os.path.expanduser("~/librealsense/build-py39/wrappers/python"),
        os.path.expanduser("~/librealsense/build/wrappers/python"),
    ]
    for path in candidates:
        if not path or not os.path.isdir(path):
            continue
        if path not in sys.path:
            sys.path.insert(0, path)
        return path
    return None


class RealSenseStereoCapture:
    def __init__(
        self,
        stream: str = "infrared",
        width: int = 848,
        height: int = 800,
        fps: int = 30,
    ) -> None:
        configure_realsense_python_path()
        import pyrealsense2 as rs

        # initialization
        self._rs = rs
        self._pipeline = rs.pipeline()
        self._config = rs.config()
        self._stream = stream

        if stream == "infrared":
            # T265 exposes its stereo pair as fisheye streams. D4xx cameras use
            # infrared streams instead, but this adapter targets the connected
            # T265 under ~/librealsense.
            self._config.enable_stream(rs.stream.fisheye, 1, width, height, rs.format.y8, fps)
            self._config.enable_stream(rs.stream.fisheye, 2, width, height, rs.format.y8, fps)
        elif stream == "color_depth":
            self._config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            self._config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        else:
            raise ValueError("--realsense-stream must be infrared or color_depth")

        active_profile = self._pipeline.start(self._config)
        self.calibration = None
        if stream == "infrared":
            left_profile = active_profile.get_stream(rs.stream.fisheye, 1)
            right_profile = active_profile.get_stream(rs.stream.fisheye, 2)
            device = active_profile.get_device()
            device_name = device.get_info(rs.camera_info.name)
            serial = device.get_info(rs.camera_info.serial_number)
            self.calibration = calibration_from_realsense_profiles(
                left_profile,
                right_profile,
                device_name=device_name,
                serial=serial,
            )
            print(format_calibration_summary(self.calibration), file=sys.stderr)

    def close(self) -> None:
        self._pipeline.stop()

    def frames(self) -> Iterator[StereoFrame]:
        while True:
            frames = self._pipeline.wait_for_frames()
            timestamp = time.perf_counter()
            # Convert to numpy
            if self._stream == "infrared":
                left_frame = frames.get_fisheye_frame(1)
                right_frame = frames.get_fisheye_frame(2)
                if not left_frame or not right_frame:
                    raise RuntimeError("Failed to read both RealSense fisheye streams")
                left = np.asanyarray(left_frame.get_data())
                right = np.asanyarray(right_frame.get_data())
            else:
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    raise RuntimeError("Failed to read RealSense color/depth streams")
                left = _to_gray(np.asanyarray(color_frame.get_data()))
                depth = np.asanyarray(depth_frame.get_data())
                right = cv2.convertScaleAbs(depth, alpha=0.03)

            yield StereoFrame(
                left=left,
                right=right,
                left_time=timestamp,
                right_time=timestamp,
            )


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def split_side_by_side_frame(image: np.ndarray, timestamp: float) -> StereoFrame:
    gray = _to_gray(image)
    if gray.shape[1] < 2 or gray.shape[1] % 2 != 0:
        raise ValueError(
            f"Expected an even-width side-by-side stereo image, got {gray.shape}"
        )
    mid_x = gray.shape[1] // 2
    return StereoFrame(
        left=gray[:, :mid_x].copy(),
        right=gray[:, mid_x:].copy(),
        left_time=timestamp,
        right_time=timestamp,
    )


def _as_xf(matrix: Sequence[Sequence[float]]) -> np.ndarray:
    xf = np.asarray(matrix, dtype=np.float32)
    if xf.shape == (3, 4):
        xf4 = np.eye(4, dtype=np.float32)
        xf4[:3, :] = xf
        return xf4
    if xf.shape == (4, 4):
        return xf
    raise ValueError("camera_to_world_xf must be a 3x4 or 4x4 matrix")


def _camera_from_config(config: Dict) -> CameraModel:
    model = config.get("model", "pinhole").lower()
    width = int(config["width"])
    height = int(config["height"])
    fx = float(config["fx"])
    fy = float(config["fy"])
    cx = float(config["cx"])
    cy = float(config["cy"])
    camera_to_world_xf = _as_xf(config.get("camera_to_world_xf", np.eye(4)))

    if model in {"pinhole", "pinholeplane"}:
        return PinholePlaneCameraModel(
            width,
            height,
            (fx, fy),
            (cx, cy),
            [],
            camera_to_world_xf=camera_to_world_xf,
        )

    if model in {"fisheye62", "fisheye"}:
        coeffs = config.get("distortion", [0.0] * 8)
        if len(coeffs) != 8:
            raise ValueError("fisheye62 cameras require 8 distortion values")
        return Fisheye62CameraModel(
            width,
            height,
            (fx, fy),
            (cx, cy),
            coeffs,
            camera_to_world_xf=camera_to_world_xf,
        )

    raise ValueError(f"Unsupported camera model: {config['model']}")


def load_stereo_calibration(path: str) -> RealSenseStereoCalibration:
    with open(path, "r", encoding="utf-8") as fp:
        config = json.load(fp)

    camera_configs = config.get("cameras")
    if not isinstance(camera_configs, list) or len(camera_configs) != 2:
        raise ValueError("Calibration JSON must contain exactly two cameras")

    cameras = [_camera_from_config(camera_config) for camera_config in camera_configs]
    camera_angles = config.get("camera_angles", [0.0, 0.0])
    if len(camera_angles) != 2:
        raise ValueError("camera_angles must contain exactly two values")

    baseline_mm = float(
        np.linalg.norm(
            cameras[1].camera_to_world_xf[:3, 3]
            - cameras[0].camera_to_world_xf[:3, 3]
        )
    )
    return RealSenseStereoCalibration(
        cameras=cameras,
        camera_angles=[float(angle) for angle in camera_angles],
        baseline_mm=baseline_mm,
    )


def input_frame_from_stereo(
    frame: StereoFrame,
    calibration: RealSenseStereoCalibration,
) -> InputFrame:
    return InputFrame(
        views=[
            ViewData(
                image=frame.left,
                camera=calibration.cameras[0],
                camera_angle=calibration.camera_angles[0],
            ),
            ViewData(
                image=frame.right,
                camera=calibration.cameras[1],
                camera_angle=calibration.camera_angles[1],
            ),
        ]
    )


def make_preview_image(
    frame: StereoFrame,
    input_frame: InputFrame,
    hand_counts: Dict[int, int],
    landmark_sets: Optional[Dict[int, np.ndarray]] = None,
    tracking_mode: str = "",
    fps: float = 0.0,
    inference_ms: float = 0.0,
) -> np.ndarray:
    left = cv2.cvtColor(frame.left, cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(frame.right, cv2.COLOR_GRAY2BGR)
    for landmarks in (landmark_sets or {}).values():
        left_pixels, left_visible = project_landmarks(
            input_frame.views[0].camera, landmarks
        )
        right_pixels, right_visible = project_landmarks(
            input_frame.views[1].camera, landmarks
        )
        left = draw_landmarks(left, left_pixels, left_visible)
        right = draw_landmarks(right, right_pixels, right_visible)
    if left.shape[0] != right.shape[0]:
        right = cv2.resize(right, (right.shape[1], left.shape[0]))
    preview = np.hstack([left, right])

    split_x = left.shape[1]
    cv2.line(preview, (split_x, 0), (split_x, preview.shape[0] - 1), (0, 255, 255), 1)
    cv2.putText(
        preview,
        "left",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        "right",
        (split_x + 12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    status = (
        f"views={len(input_frame.views)} "
        f"hands={len(hand_counts)} hand={format_hand_labels(hand_counts)} "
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


def format_hand_labels(hand_counts: Dict[int, int]) -> str:
    labels = {LEFT_HAND: "left", RIGHT_HAND: "right"}
    return ",".join(labels.get(index, str(index)) for index in sorted(hand_counts)) or "none"


def load_generic_hand_model(root: str):
    hand_model_path = os.path.join(root, "dataset", "generic_hand_model.json")
    return load_hand_model_from_dict(_load_json(hand_model_path))


def choose_bootstrap_detector(args: argparse.Namespace) -> BootstrapDetector:
    if args.bootstrap == "manual":
        return ManualBootstrapDetector(args.bootstrap_hand, args.bootstrap_z_mm)
    if args.bootstrap == "mediapipe":
        if not args.mediapipe_model:
            raise ValueError("--mediapipe-model is required with --bootstrap mediapipe")
        detector = MediaPipeTasksDetector(args.mediapipe_model)
        return MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand=args.hand,
            min_valid_landmarks=8,
            min_depth_mm=100.0,
            max_depth_mm=1000.0,
            max_reprojection_error_px=args.max_reprojection_error,
        )
    raise ValueError(f"Unsupported bootstrap detector: {args.bootstrap}")


def select_runtime_calibration(
    args: argparse.Namespace, capture
) -> RealSenseStereoCalibration:
    if args.source == "realsense":
        calibration = getattr(capture, "calibration", None)
        if calibration is None:
            raise ValueError(
                "RealSense UmeTrack inference requires synchronized T265 fisheye streams"
            )
        return calibration
    if not args.calibration:
        raise ValueError("--calibration is required for OpenCV camera sources")
    return load_stereo_calibration(args.calibration)


def tracking_to_jsonable(tracking_result: TrackingResult, hand_model) -> Dict:
    hands = {}
    for hand_idx, hand_pose in tracking_result.hand_poses.items():
        landmarks = landmarks_from_hand_pose(hand_model, hand_pose, hand_idx)
        hands[str(hand_idx)] = {
            "num_views": int(tracking_result.num_views.get(hand_idx, 0)),
            "joint_angles": hand_pose.joint_angles.tolist(),
            "wrist_xform": hand_pose.wrist_xform.tolist(),
            "landmarks": landmarks.tolist(),
        }
    return {"hands": hands}


def accept_relocalization(
    previous_tracking: Dict[int, SingleHandPose],
    detected_tracking: Dict[int, SingleHandPose],
) -> Dict[int, SingleHandPose]:
    if previous_tracking and detected_tracking:
        if set(previous_tracking) != set(detected_tracking):
            return {}
    return detected_tracking


def track_frame_safely(
    tracker,
    input_frame,
    hand_model,
    bootstrap_tracking,
    camera_angles,
    min_num_crops: int,
) -> TrackingResult:
    try:
        crop_cameras = tracker.gen_crop_cameras(
            [view.camera for view in input_frame.views],
            camera_angles,
            hand_model,
            bootstrap_tracking,
            min_num_crops=min_num_crops,
        )
        return tracker.track_frame(input_frame, hand_model, crop_cameras)
    except (ValueError, np.linalg.LinAlgError) as error:
        print(f"Tracking crop rejected: {error}", file=sys.stderr)
        return TrackingResult()


def run_realtime(args: argparse.Namespace) -> None:
    root = os.path.dirname(__file__)
    capture_source = make_stereo_capture(args)
    capture = LatestFrameCapture(capture_source)
    detector = None
    try:
        calibration = select_runtime_calibration(args, capture_source)
        hand_model = load_generic_hand_model(root)
        model = load_pretrained_model(
            args.model
            or os.path.join(root, "pretrained_models", "pretrained_weights.torch")
        )
        model.eval()
        tracker = HandTracker(model, HandTrackerOpts())
        detector = choose_bootstrap_detector(args)
        state = TrackingStateMachine(
            relocalize_interval=args.relocalize_interval,
            max_failures=3,
        )
        previous_tracking: Dict[int, SingleHandPose] = {}
        previous_completion_time = time.perf_counter()
        smoothed_fps = 0.0
        for frame_idx, frame in enumerate(capture.frames()):
            input_frame = input_frame_from_stereo(frame, calibration)
            bootstrap_tracking = previous_tracking
            if state.should_detect(frame_idx):
                detected_tracking = detector.detect(input_frame)
                detected_tracking = accept_relocalization(
                    previous_tracking, detected_tracking
                )
                if detected_tracking:
                    bootstrap_tracking = detected_tracking
                    state.on_detection(True)
                elif state.mode == TrackingMode.DETECTING:
                    bootstrap_tracking = {}

            inference_start = time.perf_counter()
            tracking_result = track_frame_safely(
                tracker,
                input_frame,
                hand_model,
                bootstrap_tracking,
                calibration.camera_angles,
                args.min_num_crops,
            )
            inference_ms = (time.perf_counter() - inference_start) * 1000.0
            tracking_success = bool(tracking_result.hand_poses)
            state.on_tracking(tracking_success)
            if tracking_success:
                previous_tracking = dict(tracking_result.hand_poses)
            elif state.mode == TrackingMode.DETECTING:
                previous_tracking = {}
                tracker.reset_history()

            now = time.perf_counter()
            instantaneous_fps = 1.0 / max(now - previous_completion_time, 1e-9)
            smoothed_fps = (
                instantaneous_fps
                if smoothed_fps == 0.0
                else 0.9 * smoothed_fps + 0.1 * instantaneous_fps
            )
            previous_completion_time = now
            landmark_sets = {
                hand_idx: landmarks_from_hand_pose(hand_model, hand_pose, hand_idx)
                for hand_idx, hand_pose in tracking_result.hand_poses.items()
            }
            if args.preview:
                preview = make_preview_image(
                    frame,
                    input_frame,
                    tracking_result.num_views,
                    landmark_sets=landmark_sets,
                    tracking_mode=state.mode.value,
                    fps=smoothed_fps,
                    inference_ms=inference_ms,
                )
                cv2.imshow(args.preview_window, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

            if args.json_output:
                print(
                    json.dumps(
                        {
                            "frame": frame_idx,
                            "timestamp": max(frame.left_time, frame.right_time),
                            "timestamp_delta_ms": frame.timestamp_delta_ms,
                            "tracking_mode": state.mode.value,
                            "fps": smoothed_fps,
                            "inference_ms": inference_ms,
                            **tracking_to_jsonable(tracking_result, hand_model),
                        },
                        separators=(",", ":"),
                    ),
                    flush=True,
                )

            if args.max_frames and frame_idx + 1 >= args.max_frames:
                break
    finally:
        capture.close()
        close_detector = getattr(detector, "close", None) if detector is not None else None
        if close_detector is not None:
            close_detector()
        if getattr(args, "preview", False):
            cv2.destroyWindow(args.preview_window)


def run_preview_only(args: argparse.Namespace) -> None:
    capture = make_stereo_capture(args)
    try:
        for frame_idx, frame in enumerate(capture.frames()):
            left_camera = PinholePlaneCameraModel(
                frame.left.shape[1],
                frame.left.shape[0],
                (1.0, 1.0),
                (frame.left.shape[1] / 2.0, frame.left.shape[0] / 2.0),
                [],
            )
            right_camera = PinholePlaneCameraModel(
                frame.right.shape[1],
                frame.right.shape[0],
                (1.0, 1.0),
                (frame.right.shape[1] / 2.0, frame.right.shape[0] / 2.0),
                [],
            )
            input_frame = InputFrame(
                views=[
                    ViewData(image=frame.left, camera=left_camera, camera_angle=0.0),
                    ViewData(image=frame.right, camera=right_camera, camera_angle=0.0),
                ]
            )
            preview = make_preview_image(frame, input_frame, {})
            cv2.imshow(args.preview_window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if args.max_frames and frame_idx + 1 >= args.max_frames:
                break
    finally:
        capture.close()
        cv2.destroyWindow(args.preview_window)


def make_stereo_capture(args: argparse.Namespace):
    if args.source == "opencv":
        return OpenCVStereoCapture(
            args.left_camera,
            args.right_camera,
            width=args.width,
            height=args.height,
        )
    if args.source == "realsense":
        return RealSenseStereoCapture(
            stream=args.realsense_stream,
            width=args.width or args.realsense_width,
            height=args.height or args.realsense_height,
            fps=args.realsense_fps,
        )
    raise ValueError(f"Unsupported source: {args.source}")


def run_realsense_preview(args: argparse.Namespace) -> None:
    capture = RealSenseStereoCapture(
        stream=args.realsense_stream,
        width=args.width or args.realsense_width,
        height=args.height or args.realsense_height,
        fps=args.realsense_fps,
    )
    try:
        for frame_idx, frame in enumerate(capture.frames()):
            left_camera = PinholePlaneCameraModel(
                frame.left.shape[1],
                frame.left.shape[0],
                (1.0, 1.0),
                (frame.left.shape[1] / 2.0, frame.left.shape[0] / 2.0),
                [],
            )
            right_camera = PinholePlaneCameraModel(
                frame.right.shape[1],
                frame.right.shape[0],
                (1.0, 1.0),
                (frame.right.shape[1] / 2.0, frame.right.shape[0] / 2.0),
                [],
            )
            input_frame = InputFrame(
                views=[
                    ViewData(image=frame.left, camera=left_camera, camera_angle=0.0),
                    ViewData(image=frame.right, camera=right_camera, camera_angle=0.0),
                ]
            )
            preview = make_preview_image(frame, input_frame, {})
            cv2.putText(
                preview,
                f"RealSense {args.realsense_stream} frame={frame_idx}",
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(args.preview_window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if args.max_frames and frame_idx + 1 >= args.max_frames:
                break
    finally:
        capture.close()
        cv2.destroyWindow(args.preview_window)


def run_single_camera_preview(args: argparse.Namespace) -> None:
    capture = OpenCVSingleCapture(
        args.left_camera,
        width=args.width,
        height=args.height,
    )
    try:
        for frame_idx, (image, timestamp) in enumerate(capture.frames()):
            display = image
            if display.ndim == 2:
                display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
            cv2.putText(
                display,
                f"camera={args.left_camera} frame={frame_idx} t={timestamp:.3f}",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(args.preview_window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if args.max_frames and frame_idx + 1 >= args.max_frames:
                break
    finally:
        capture.close()
        cv2.destroyWindow(args.preview_window)


def run_split_single_device_preview(args: argparse.Namespace) -> None:
    capture = OpenCVSingleCapture(
        args.left_camera,
        width=args.width,
        height=args.height,
    )
    try:
        for frame_idx, (image, timestamp) in enumerate(capture.frames()):
            frame = split_side_by_side_frame(image, timestamp)
            left_camera = PinholePlaneCameraModel(
                frame.left.shape[1],
                frame.left.shape[0],
                (1.0, 1.0),
                (frame.left.shape[1] / 2.0, frame.left.shape[0] / 2.0),
                [],
            )
            right_camera = PinholePlaneCameraModel(
                frame.right.shape[1],
                frame.right.shape[0],
                (1.0, 1.0),
                (frame.right.shape[1] / 2.0, frame.right.shape[0] / 2.0),
                [],
            )
            input_frame = InputFrame(
                views=[
                    ViewData(image=frame.left, camera=left_camera, camera_angle=0.0),
                    ViewData(image=frame.right, camera=right_camera, camera_angle=0.0),
                ]
            )
            preview = make_preview_image(frame, input_frame, {})
            cv2.putText(
                preview,
                f"single device camera={args.left_camera} frame={frame_idx}",
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(args.preview_window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if args.max_frames and frame_idx + 1 >= args.max_frames:
                break
    finally:
        capture.close()
        cv2.destroyWindow(args.preview_window)


def scan_cameras(max_index: int) -> None:
    print("Scanning OpenCV camera indices...")
    for camera_idx in range(max_index + 1):
        capture = cv2.VideoCapture(camera_idx)
        opened = capture.isOpened()
        ok = False
        shape = None
        if opened:
            ok, frame = capture.read()
            if ok:
                shape = tuple(frame.shape)
        capture.release()
        if opened and ok:
            print(f"{camera_idx}: available shape={shape}")
        elif opened:
            print(f"{camera_idx}: opened but could not read a frame")
        else:
            print(f"{camera_idx}: unavailable")


def _sample_calibration() -> Dict:
    left_xf = np.eye(4, dtype=np.float32)
    right_xf = np.eye(4, dtype=np.float32)
    right_xf[0, 3] = 64.0
    return {
        "camera_angles": [0.0, 0.0],
        "cameras": [
            {
                "model": "pinhole",
                "width": 640,
                "height": 480,
                "fx": 420.0,
                "fy": 420.0,
                "cx": 320.0,
                "cy": 240.0,
                "camera_to_world_xf": left_xf.tolist(),
            },
            {
                "model": "pinhole",
                "width": 640,
                "height": 480,
                "fx": 420.0,
                "fy": 420.0,
                "cx": 320.0,
                "cy": 240.0,
                "camera_to_world_xf": right_xf.tolist(),
            },
        ],
    }


def run_self_test() -> None:
    parser = build_arg_parser()
    preview_only_args = parser.parse_args(["--preview-only"])
    single_preview_args = parser.parse_args(["--single-camera-preview"])
    scan_args = parser.parse_args(["--scan-cameras"])
    split_args = parser.parse_args(["--split-single-device"])
    realsense_args = parser.parse_args(["--source", "realsense"])
    assert preview_only_args.preview_only
    assert single_preview_args.single_camera_preview
    assert scan_args.scan_cameras
    assert split_args.split_single_device
    assert realsense_args.source == "realsense"

    calibration_config = _sample_calibration()
    cameras = [_camera_from_config(camera_config) for camera_config in calibration_config["cameras"]]
    calibration = RealSenseStereoCalibration(
        cameras,
        calibration_config["camera_angles"],
        baseline_mm=64.0,
    )
    frame = StereoFrame(
        left=np.zeros((480, 640), dtype=np.uint8),
        right=np.zeros((480, 640), dtype=np.uint8),
        left_time=10.0,
        right_time=10.001,
    )
    input_frame = input_frame_from_stereo(frame, calibration)
    detector = ManualBootstrapDetector()
    detected = detector.detect(input_frame)
    preview = make_preview_image(frame, input_frame, {})
    side_by_side = np.zeros((480, 1280), dtype=np.uint8)
    side_by_side[:, :640] = 25
    side_by_side[:, 640:] = 200
    split_frame = split_side_by_side_frame(side_by_side, 10.0)

    assert len(input_frame.views) == 2
    assert input_frame.views[0].image.shape == (480, 640)
    assert input_frame.views[1].camera.width == 640
    assert preview.shape == (480, 1280, 3)
    assert preview.dtype == np.uint8
    assert split_frame.left.shape == (480, 640)
    assert split_frame.right.shape == (480, 640)
    assert int(split_frame.left.mean()) == 25
    assert int(split_frame.right.mean()) == 200
    assert abs(frame.timestamp_delta_ms - 1.0) < 1e-6
    assert LEFT_HAND in detected
    assert detected[LEFT_HAND].joint_angles.shape == (20,)
    assert detected[LEFT_HAND].wrist_xform.shape == (4, 4)
    print("realtime stereo adapter self-test ok")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Realtime stereo-camera adapter for UmeTrack."
    )
    parser.add_argument("--calibration", help="Path to stereo calibration JSON")
    parser.add_argument("--model", help="Optional pretrained UmeTrack model path")
    parser.add_argument("--left-camera", type=int, default=0)
    parser.add_argument("--right-camera", type=int, default=1)
    parser.add_argument("--source", choices=["opencv", "realsense"], default="opencv")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--min-num-crops", type=int, default=2)
    parser.add_argument("--relocalize-interval", type=int, default=30)
    parser.add_argument(
        "--bootstrap",
        choices=["manual", "mediapipe"],
        default="manual",
        help="Crop bootstrap strategy. Manual is for pipeline smoke tests.",
    )
    parser.add_argument("--bootstrap-hand", choices=["left", "right"], default="left")
    parser.add_argument("--bootstrap-z-mm", type=float, default=450.0)
    parser.add_argument(
        "--hand",
        choices=["auto", "left", "right"],
        default="auto",
        help="Single hand to initialize; auto uses MediaPipe handedness.",
    )
    parser.add_argument(
        "--mediapipe-model",
        help="Path to the MediaPipe hand_landmarker.task model.",
    )
    parser.add_argument(
        "--max-reprojection-error",
        type=float,
        default=8.0,
        help="Maximum median stereo bootstrap reprojection error in pixels.",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="Write one JSON landmark record per processed frame to stdout.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show a live left/right camera preview. Press q or Esc to exit.",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Only show live left/right camera preview; skip calibration and UmeTrack.",
    )
    parser.add_argument(
        "--single-camera-preview",
        action="store_true",
        help="Show one camera only, using --left-camera as the index.",
    )
    parser.add_argument(
        "--split-single-device",
        action="store_true",
        help=(
            "Open one side-by-side stereo device from --left-camera and split "
            "each frame into left/right halves."
        ),
    )
    parser.add_argument(
        "--scan-cameras",
        action="store_true",
        help="Try camera indices from 0 through --scan-max-index.",
    )
    parser.add_argument("--scan-max-index", type=int, default=5)
    parser.add_argument(
        "--realsense-stream",
        choices=["infrared", "color_depth"],
        default="infrared",
    )
    parser.add_argument("--realsense-width", type=int, default=848)
    parser.add_argument("--realsense-height", type=int, default=800)
    parser.add_argument("--realsense-fps", type=int, default=30)
    parser.add_argument("--preview-window", default="UmeTrack stereo preview")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.scan_cameras:
        scan_cameras(args.scan_max_index)
        return
    if args.single_camera_preview:
        run_single_camera_preview(args)
        return
    if args.source == "realsense" and args.preview_only:
        run_realsense_preview(args)
        return
    if args.split_single_device:
        run_split_single_device_preview(args)
        return
    if args.preview_only:
        run_preview_only(args)
        return
    if args.source != "realsense" and not args.calibration:
        raise SystemExit(
            "--calibration is required for OpenCV inference"
        )
    if args.relocalize_interval <= 0:
        raise SystemExit("--relocalize-interval must be positive")
    run_realtime(args)


if __name__ == "__main__":
    main()
