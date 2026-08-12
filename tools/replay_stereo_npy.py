#!/usr/bin/env python3
"""Replay recorded stereo frames through the realtime pipeline, offline.

Processes every frame deterministically (no frame dropping, no preview), so
different pipeline configurations can be compared on identical input data.
Accepts all run_realtime_stereo.py tracking options.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np

import run_realtime_stereo as rt
from lib.realtime.bootstrap import (
    confirmed_hand_indices,
    confirmed_hand_view_counts,
)
from lib.realtime.calibration import load_stereo_calibration
from lib.realtime.capture import StereoFrame
from lib.realtime.palm_crop import PalmStereoBootstrapDetector
from lib.realtime.palm_pipeline import PalmRuntimeCoordinator
from lib.realtime.state import MultiHandTrackingCoordinator
from lib.models.model_loader import load_pretrained_model
from lib.tracker.tracker import HandTracker, HandTrackerOpts, InputFrame, ViewData
from lib.tracker.tracking_result import TrackingResult


def build_parser():
    parser = rt.build_arg_parser()
    parser.add_argument("--recording-dir", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = os.path.join(os.path.dirname(__file__), "..")

    lefts = np.load(os.path.join(args.recording_dir, "left.npy"))
    rights = np.load(os.path.join(args.recording_dir, "right.npy"))
    calibration = load_stereo_calibration(
        os.path.join(args.recording_dir, "calibration.json")
    )

    hand_model = rt.load_generic_hand_model(root)
    model = load_pretrained_model(
        args.model or os.path.join(root, "pretrained_models", "pretrained_weights.torch")
    )
    model.eval()
    tracker = HandTracker(model, HandTrackerOpts())
    detector = rt.choose_bootstrap_detector(
        args, calibration, crop_image_size=model.getInputImageSizes()
    )
    palm_runtime = (
        PalmRuntimeCoordinator(args.single_view_grace)
        if isinstance(detector, PalmStereoBootstrapDetector)
        else None
    )
    state = MultiHandTrackingCoordinator(
        verify_interval=args.relocalize_interval,
        search_interval=args.search_interval,
        max_misses=args.max_detection_misses,
        max_wrist_distance_mm=args.max_relock_distance_mm,
        suspend_frames=args.suspend_frames,
    )
    scale_calibrator = rt.OnlineScaleCalibrator(args.scale_calibration_samples)
    enhancer = (
        cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        if args.umetrack_enhance == "clahe"
        else None
    )

    previous_tracking = {}
    previous_landmark_sets = {}
    records = []
    start = time.perf_counter()
    for frame_idx in range(len(lefts)):
        frame = StereoFrame(
            left=lefts[frame_idx],
            right=rights[frame_idx],
            left_time=frame_idx / 30.0,
            right_time=frame_idx / 30.0,
        )
        input_frame = rt.input_frame_from_stereo(frame, calibration)
        tracking_input = input_frame
        if enhancer is not None:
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
        if palm_runtime is not None:
            palm_runtime.begin_frame()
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
                    previous_landmark_sets if len(previous_tracking) == 1 else None
                ),
            )
        else:
            detected_tracking = {}
        confirmed = None
        if detection_ran and previous_tracking:
            view_detections = getattr(detector, "last_view_detections", None)
            if view_detections is not None:
                if palm_runtime is not None:
                    confirmed = palm_runtime.filter_confirmed_views(
                        confirmed_hand_view_counts(
                            previous_tracking,
                            view_detections,
                            calibration.cameras,
                            radius_px=args.confirm_radius_px,
                        )
                    )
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
            tracking_result = rt.track_frame_safely(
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
                previous_hand_indices,
                set(previous_tracking),
                detection_ran,
                set(detected_tracking),
            )
        calibrated_model = scale_calibrator.observe(tracking_result, hand_model)
        if calibrated_model is not None:
            hand_model = calibrated_model
            tracker.reset_history()
            print(
                f"Hand scale calibrated: {scale_calibrator.scale:.4f}",
                file=sys.stderr,
            )

        record = {
            "frame": frame_idx,
            "tracking_mode": state.mode(len(previous_tracking)).value,
            "hand_scale": scale_calibrator.scale,
            "inference_ms": inference_ms,
            **rt.tracking_to_jsonable(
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
        }
        previous_landmark_sets = {
            int(hand_idx): np.array(hand["landmarks"])
            for hand_idx, hand in record["hands"].items()
        }
        if detection_ran:
            record["detected"] = {
                str(hand_idx): np.asarray(pose.wrist_xform)[:3, 3].tolist()
                for hand_idx, pose in detected_tracking.items()
            }
            view_detections = getattr(detector, "last_view_detections", None)
            if view_detections is not None:
                record["view_detection_counts"] = [
                    len(view) for view in view_detections
                ]
        records.append(record)

    elapsed = time.perf_counter() - start
    with open(args.output, "w") as fp:
        for record in records:
            fp.write(json.dumps(record, separators=(",", ":")) + "\n")
    tracked = sum(1 for r in records if r["hands"])
    print(
        f"Replayed {len(records)} frames in {elapsed:.1f}s | "
        f"tracked {tracked} ({100 * tracked / len(records):.0f}%) -> {args.output}"
    )


if __name__ == "__main__":
    main()
