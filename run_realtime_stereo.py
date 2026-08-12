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
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from lib.common.camera import PinholePlaneCameraModel
from lib.common.hand import scaled_hand_model
from lib.models.model_loader import load_pretrained_model
from lib.realtime.bootstrap import (
    MediaPipeStereoBootstrapDetector,
    MediaPipeTasksDetector,
    confirmed_hand_indices,
    confirmed_hand_view_counts,
)
from lib.realtime.calibration import (
    RealSenseStereoCalibration,
    calibration_from_config,
    calibration_to_jsonable,
    load_stereo_calibration,
)
from lib.realtime.capture import (
    LatestFrameCapture,
    OpenCVSingleCapture,
    OpenCVStereoCapture,
    RealSenseStereoCapture,
    StereoFrame,
    make_stereo_capture,
    split_side_by_side_frame,
)
from lib.realtime.palm import LiteRTPalmDetector
from lib.realtime.palm_crop import PalmStereoBootstrapDetector
from lib.realtime.palm_pipeline import (
    PalmRuntimeCoordinator,
    track_frame_with_palm_crops,
)
from lib.realtime.rectify import FisheyeDetectionRectifier
from lib.realtime.overlay import (
    diagnostics_to_jsonable,
    format_hand_labels,
    format_tracking_diagnostics,
    make_preview_image,
    wrist_separation_mm,
)
from lib.realtime.state import MultiHandTrackingCoordinator
from lib.tracker.perspective_crop import landmarks_from_hand_pose
from lib.tracker.tracker import HandTracker, HandTrackerOpts, InputFrame, ViewData
from lib.tracker.tracking_result import SingleHandPose, TrackingResult
from lib.tracker.video_pose_data import _load_json, load_hand_model_from_dict


LEFT_HAND = 0
RIGHT_HAND = 1


class BootstrapDetector:
    """Detector contract for UmeTrack crop initialization.

    The detector returns a coarse UmeTrack-like pose only for crop generation.
    It does not need to be perfect; after initialization, HandTracker's temporal
    memory can continue from the previous UmeTrack output.
    """

    def detect(
        self,
        input_frame: InputFrame,
        frame_index: Optional[int] = None,
        known_hand_landmarks: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[int, SingleHandPose]:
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

    def detect(
        self,
        input_frame: InputFrame,
        frame_index: Optional[int] = None,
        known_hand_landmarks: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[int, SingleHandPose]:
        wrist_xform = np.eye(4, dtype=np.float32)
        wrist_xform[:3, 3] = np.array([0.0, 0.0, self._z_mm], dtype=np.float32)
        return {
            self._hand_idx: SingleHandPose(
                joint_angles=np.zeros(20, dtype=np.float32),
                wrist_xform=wrist_xform,
                hand_confidence=1.0,
            )
        }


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


def load_generic_hand_model(root: str):
    hand_model_path = os.path.join(root, "dataset", "generic_hand_model.json")
    return load_hand_model_from_dict(_load_json(hand_model_path))


def choose_bootstrap_detector(
    args: argparse.Namespace,
    calibration: Optional[RealSenseStereoCalibration] = None,
    crop_image_size: Tuple[int, int] = (96, 96),
) -> BootstrapDetector:
    if args.bootstrap == "manual":
        return ManualBootstrapDetector(args.bootstrap_hand, args.bootstrap_z_mm)
    if args.bootstrap == "mediapipe":
        if not args.mediapipe_model:
            raise ValueError("--mediapipe-model is required with --bootstrap mediapipe")
        detector = MediaPipeTasksDetector(
            args.mediapipe_model,
            num_hands=2 if args.hand == "auto" else 1,
            min_detection_confidence=args.detection_confidence,
            min_presence_confidence=args.detection_confidence,
        )
        rectifiers = None
        if calibration is not None and args.detect_fov_deg > 0:
            rectifiers = [
                FisheyeDetectionRectifier(camera, fov_deg=args.detect_fov_deg)
                for camera in calibration.cameras
            ]
        return MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand=args.hand,
            min_valid_landmarks=8,
            min_depth_mm=100.0,
            max_depth_mm=1000.0,
            max_reprojection_error_px=args.max_reprojection_error,
            rectifiers=rectifiers,
            stale_view_max_age=args.stale_view_age,
        )
    if args.bootstrap == "palm":
        detector = LiteRTPalmDetector(
            args.palm_model,
            score_threshold=args.detection_confidence,
            nms_iou=args.palm_nms_iou,
        )
        rectifiers = None
        if calibration is not None and args.detect_fov_deg > 0:
            rectifiers = [
                FisheyeDetectionRectifier(camera, fov_deg=args.detect_fov_deg)
                for camera in calibration.cameras
            ]
        return PalmStereoBootstrapDetector(
            detector=detector,
            hand=args.hand,
            rectifiers=rectifiers,
            roi_scale=args.palm_roi_scale,
            max_reprojection_error_px=args.palm_max_reprojection_error,
            crop_image_size=crop_image_size,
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


def tracking_to_jsonable(
    tracking_result: TrackingResult,
    hand_model,
    hand_metadata: Optional[Dict[int, Dict]] = None,
) -> Dict:
    hands = {}
    for hand_idx, hand_pose in tracking_result.hand_poses.items():
        landmarks = landmarks_from_hand_pose(hand_model, hand_pose, hand_idx)
        record = {
            "num_views": int(tracking_result.num_views.get(hand_idx, 0)),
            "joint_angles": hand_pose.joint_angles.tolist(),
            "wrist_xform": hand_pose.wrist_xform.tolist(),
            "landmarks": landmarks.tolist(),
        }
        record.update((hand_metadata or {}).get(hand_idx, {}))
        hands[str(hand_idx)] = record
    return {"hands": hands}


def track_frame_safely(
    tracker,
    input_frame,
    hand_model,
    bootstrap_tracking,
    camera_angles,
    min_num_crops: int,
    calibrate_scale: bool = False,
    palm_crop_cameras: Optional[Dict[int, Dict]] = None,
    palm_seed_hands: Optional[set] = None,
) -> TrackingResult:
    try:
        if palm_crop_cameras is not None:
            return track_frame_with_palm_crops(
                tracker,
                input_frame,
                hand_model,
                bootstrap_tracking,
                camera_angles,
                min_num_crops,
                palm_crop_cameras=palm_crop_cameras,
                palm_seed_hands=palm_seed_hands,
                calibrate_scale=calibrate_scale,
            )
        crop_cameras = tracker.gen_crop_cameras(
            [view.camera for view in input_frame.views],
            camera_angles,
            hand_model,
            bootstrap_tracking,
            min_num_crops=min_num_crops,
        )
        if calibrate_scale:
            return tracker.track_frame_and_calibrate_scale(input_frame, crop_cameras)
        return tracker.track_frame(input_frame, hand_model, crop_cameras)
    except (ValueError, np.linalg.LinAlgError) as error:
        print(f"Tracking crop rejected: {error}", file=sys.stderr)
        return TrackingResult()


class OnlineScaleCalibrator:
    """Live version of the official unknown-skeleton calibration flow.

    While calibrating, the tracker runs in scale-prediction mode; once enough
    per-frame skeleton scale samples are collected the generic hand model is
    replaced with a user-scaled one and tracking continues with it.
    """

    def __init__(self, target_samples: int = 60) -> None:
        self.target_samples = target_samples
        self.samples: List[float] = []
        self.scale: Optional[float] = None

    @property
    def calibrating(self) -> bool:
        return self.target_samples > 0 and self.scale is None

    def observe(self, tracking_result: TrackingResult, hand_model):
        """Collect samples; returns the calibrated hand model once ready."""
        if not self.calibrating:
            return None
        self.samples.extend(
            float(value) for value in tracking_result.predicted_scales.values()
        )
        if len(self.samples) < self.target_samples:
            return None
        self.scale = float(np.median(self.samples))
        return scaled_hand_model(hand_model, self.scale)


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
        detector = choose_bootstrap_detector(
            args, calibration, crop_image_size=model.getInputImageSizes()
        )
        state = MultiHandTrackingCoordinator(
            verify_interval=args.relocalize_interval,
            search_interval=args.search_interval,
            max_misses=args.max_detection_misses,
            max_wrist_distance_mm=args.max_relock_distance_mm,
            suspend_frames=args.suspend_frames,
        )
        palm_runtime = (
            PalmRuntimeCoordinator(args.single_view_grace)
            if isinstance(detector, PalmStereoBootstrapDetector)
            else None
        )
        scale_calibrator = OnlineScaleCalibrator(args.scale_calibration_samples)
        enhancer = (
            cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            if args.umetrack_enhance == "clahe"
            else None
        )
        previous_tracking: Dict[int, SingleHandPose] = {}
        previous_landmark_sets: Dict[int, np.ndarray] = {}
        latest_view_detection_counts: Optional[Tuple[int, int]] = None
        latest_reprojection_errors_px: Dict[int, float] = {}
        latest_palm_roi_boxes: Dict[int, Dict[int, np.ndarray]] = {}
        previous_completion_time = time.perf_counter()
        smoothed_fps = 0.0
        for frame_idx, frame in enumerate(capture.frames()):
            if palm_runtime is not None:
                palm_runtime.begin_frame()
            input_frame = input_frame_from_stereo(frame, calibration)
            tracking_input = input_frame
            if enhancer is not None:
                # Enhance only the tracker's input; the detector applies its
                # own preprocessing on the rectified view.
                tracking_input = InputFrame(
                    views=[
                        ViewData(
                            image=enhancer.apply(view.image),
                            camera=view.camera,
                            camera_angle=view.camera_angle,
                        )
                        for view in input_frame.views
                    ]
                )
            detection_ran = state.should_detect(
                frame_idx, len(previous_tracking)
            ) or (
                palm_runtime is not None
                and palm_runtime.needs_recovery_detection
            )
            if detection_ran and palm_runtime is not None:
                detected_tracking = detector.detect(
                    input_frame,
                    frame_index=frame_idx,
                    known_hand_poses=previous_tracking,
                )
                palm_runtime.begin_detection(detector.last_metadata)
            elif detection_ran:
                detected_tracking = detector.detect(
                    input_frame,
                    frame_index=frame_idx,
                    known_hand_landmarks=(
                        previous_landmark_sets
                        if len(previous_tracking) == 1
                        else None
                    ),
                )
            else:
                detected_tracking = {}
            if detection_ran:
                latest_view_detection_counts = getattr(
                    detector, "last_view_detection_counts", None
                )
                latest_reprojection_errors_px = dict(
                    getattr(detector, "last_reprojection_errors_px", {})
                )
                latest_palm_roi_boxes = dict(
                    getattr(detector, "last_roi_boxes", {})
                )
            confirmed = None
            if detection_ran and previous_tracking:
                view_detections = getattr(detector, "last_view_detections", None)
                if view_detections is not None:
                    if palm_runtime is not None:
                        view_counts = confirmed_hand_view_counts(
                            previous_tracking,
                            view_detections,
                            calibration.cameras,
                            radius_px=args.confirm_radius_px,
                        )
                        confirmed = palm_runtime.filter_confirmed_views(view_counts)
                    else:
                        confirmed = confirmed_hand_indices(
                            previous_tracking,
                            view_detections,
                            calibration.cameras,
                            radius_px=args.confirm_radius_px,
                        )
            previous_hand_indices = set(previous_tracking)
            bootstrap_tracking, dropped_hands = state.merge(
                previous_tracking, detected_tracking, detection_ran, confirmed=confirmed
            )
            if dropped_hands:
                tracker.reset_history(sorted(dropped_hands))
            palm_seed_hands = (
                (set(detected_tracking) - previous_hand_indices)
                | (set(detected_tracking) & dropped_hands)
                if palm_runtime is not None
                else set()
            )

            inference_start = time.perf_counter()
            if bootstrap_tracking:
                tracking_result = track_frame_safely(
                    tracker,
                    tracking_input,
                    hand_model,
                    bootstrap_tracking,
                    calibration.camera_angles,
                    args.min_num_crops,
                    calibrate_scale=scale_calibrator.calibrating,
                    palm_crop_cameras=(
                        detector.last_crop_cameras
                        if palm_runtime is not None
                        else None
                    ),
                    palm_seed_hands=palm_seed_hands,
                )
            else:
                tracking_result = TrackingResult()
            inference_ms = (time.perf_counter() - inference_start) * 1000.0
            previous_tracking = dict(tracking_result.hand_poses)
            if palm_runtime is not None:
                palm_runtime.update_states(
                    previous_hands=previous_hand_indices,
                    tracked_hands=set(previous_tracking),
                    detection_ran=detection_ran,
                    stereo_detected_hands=set(detected_tracking),
                )
            calibrated_model = scale_calibrator.observe(tracking_result, hand_model)
            if calibrated_model is not None:
                hand_model = calibrated_model
                tracker.reset_history()
                print(
                    f"Hand scale calibrated: {scale_calibrator.scale:.4f} "
                    f"({len(scale_calibrator.samples)} samples)",
                    file=sys.stderr,
                )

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
            wrist_points = {
                hand_idx: np.asarray(hand_pose.wrist_xform)[:3, 3]
                for hand_idx, hand_pose in tracking_result.hand_poses.items()
            }
            wrist_separation = wrist_separation_mm(tracking_result.hand_poses)
            previous_landmark_sets = landmark_sets
            if args.preview:
                preview = make_preview_image(
                    frame,
                    input_frame,
                    tracking_result.num_views,
                    landmark_sets=landmark_sets,
                    wrist_points=wrist_points,
                    view_detection_counts=latest_view_detection_counts,
                    reprojection_errors_px=latest_reprojection_errors_px,
                    wrist_separation=wrist_separation,
                    tracking_mode=state.mode(len(previous_tracking)).value,
                    fps=smoothed_fps,
                    inference_ms=inference_ms,
                    palm_roi_boxes=latest_palm_roi_boxes,
                    palm_states=(
                        {
                            hand_idx: state.value
                            for hand_idx, state in palm_runtime.states.items()
                        }
                        if palm_runtime is not None
                        else None
                    ),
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
                            "tracking_mode": state.mode(len(previous_tracking)).value,
                            "hand_scale": scale_calibrator.scale,
                            "fps": smoothed_fps,
                            "inference_ms": inference_ms,
                            **diagnostics_to_jsonable(
                                latest_view_detection_counts,
                                latest_reprojection_errors_px,
                                wrist_separation,
                            ),
                            **tracking_to_jsonable(
                                tracking_result,
                                hand_model,
                                hand_metadata=(
                                    {
                                        hand_idx: palm_runtime.json_for_hand(hand_idx)
                                        for hand_idx in tracking_result.hand_poses
                                    }
                                    if palm_runtime is not None
                                    else None
                                ),
                            ),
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
            preview = make_preview_image(frame, preview_input_frame(frame), {})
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


def preview_input_frame(frame: StereoFrame) -> InputFrame:
    """Build display-only cameras; never use these for UmeTrack inference."""
    cameras = [
        PinholePlaneCameraModel(
            image.shape[1],
            image.shape[0],
            (1.0, 1.0),
            (image.shape[1] / 2.0, image.shape[0] / 2.0),
            [],
        )
        for image in (frame.left, frame.right)
    ]
    return InputFrame(
        [
            ViewData(frame.left, cameras[0], 0.0),
            ViewData(frame.right, cameras[1], 0.0),
        ]
    )


def run_split_single_device_preview(args: argparse.Namespace) -> None:
    capture = OpenCVSingleCapture(
        args.left_camera,
        width=args.width,
        height=args.height,
    )
    try:
        for frame_idx, (image, timestamp) in enumerate(capture.frames()):
            frame = split_side_by_side_frame(image, timestamp)
            preview = make_preview_image(frame, preview_input_frame(frame), {})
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
    calibration = calibration_from_config(calibration_config)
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
    parser.add_argument(
        "--relocalize-interval",
        type=int,
        default=30,
        help="Frames between verification detections with two hands tracked.",
    )
    parser.add_argument(
        "--search-interval",
        type=int,
        default=10,
        help="Frames between detections while searching for a second hand.",
    )
    parser.add_argument(
        "--max-detection-misses",
        type=int,
        default=3,
        help="Consecutive failed verifications before a tracked hand is dropped.",
    )
    parser.add_argument(
        "--detection-confidence",
        type=float,
        default=0.3,
        help=(
            "Palm/MediaPipe detection confidence. Low values raise recall; "
            "stereo gates filter the extra false positives."
        ),
    )
    parser.add_argument(
        "--stale-view-age",
        type=int,
        default=6,
        help=(
            "Pair a fresh single-view detection with one from up to this many "
            "frames ago in the other view. 0 disables."
        ),
    )
    parser.add_argument(
        "--suspend-frames",
        type=int,
        default=60,
        help=(
            "Frames an occluded hand stays suspended for in-place resume "
            "under its original index. 0 disables."
        ),
    )
    parser.add_argument(
        "--fisheye-exposure-us",
        type=float,
        help="Manual fisheye exposure in microseconds (disables auto-exposure).",
    )
    parser.add_argument(
        "--fisheye-gain",
        type=float,
        help="Manual fisheye gain (used with --fisheye-exposure-us).",
    )
    parser.add_argument(
        "--scale-calibration-samples",
        type=int,
        default=60,
        help=(
            "Skeleton scale samples to collect before locking a user-specific "
            "hand model. 0 keeps the generic hand model."
        ),
    )
    parser.add_argument(
        "--umetrack-enhance",
        choices=["none", "clahe"],
        default="clahe",
        help=(
            "Contrast enhancement for the tracker's input images. CLAHE "
            "measurably reduces duplicate tracks while hands cross."
        ),
    )
    parser.add_argument(
        "--detect-fov-deg",
        type=float,
        default=100.0,
        help=(
            "FOV of the rectified virtual-pinhole view used for hand "
            "detection. Set to 0 to detect on the raw fisheye images."
        ),
    )
    parser.add_argument(
        "--confirm-radius-px",
        type=float,
        default=120.0,
        help=(
            "A tracked hand counts as verified when any single-view detection "
            "lands within this pixel radius of its projected wrist."
        ),
    )
    parser.add_argument(
        "--max-relock-distance-mm",
        type=float,
        default=150.0,
        help="Wrist distance beyond which a detection no longer confirms a track.",
    )
    parser.add_argument(
        "--bootstrap",
        choices=["palm", "manual", "mediapipe"],
        default="palm",
        help="Crop bootstrap strategy. Palm is the production default.",
    )
    parser.add_argument("--bootstrap-hand", choices=["left", "right"], default="left")
    parser.add_argument("--bootstrap-z-mm", type=float, default=450.0)
    parser.add_argument(
        "--hand",
        choices=["auto", "left", "right"],
        default="auto",
        help="Hand selection; auto allows MediaPipe to initialize both hands.",
    )
    parser.add_argument(
        "--mediapipe-model",
        help="Path to the MediaPipe hand_landmarker.task model.",
    )
    parser.add_argument(
        "--palm-model",
        default=os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "mediapipe_hand_landmarker",
                "models",
                "hand_detector.tflite",
            )
        ),
        help="Path to the extracted standalone hand_detector.tflite model.",
    )
    parser.add_argument("--palm-nms-iou", type=float, default=0.3)
    parser.add_argument("--palm-roi-scale", type=float, default=2.0)
    parser.add_argument(
        "--palm-max-reprojection-error", type=float, default=12.0
    )
    parser.add_argument("--single-view-grace", type=int, default=6)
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
