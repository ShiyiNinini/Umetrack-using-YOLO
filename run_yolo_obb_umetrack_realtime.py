#!/usr/bin/env python3
"""Realtime native T265 YOLO-OBB bootstrap and UmeTrack tracking."""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lib.realtime.capture import RealSenseStereoCapture
from lib.realtime.calibration import load_stereo_calibration
from lib.realtime.calibration import KannalaBrandt4CameraModel
from lib.realtime.yolo_obb import YoloObbDetector
from lib.realtime.yolo_bootstrap import YoloStereoBootstrap
from lib.realtime.yolo_state import YoloTrackingCoordinator, evaluate_watchdog
from lib.realtime.overlay import make_preview_image, render_yolo_detections
from lib.tracker.tracker import HandTracker, HandTrackerOpts

from run_yolo_obb_umetrack_replay import (
    DEFAULT_MODEL, MODEL_CHOICES, FrameResult, ReplayRuntime, _landmarks_for_pose,
    resolve_model_path,
    process_frame,
)

FrameDiagnostics = FrameResult


def _validate_calibration(configured, factory) -> None:
    """Require native T265 KB4 calibration and agreement with device factory data."""
    if not configured or len(getattr(configured, "cameras", ())) != 2:
        raise ValueError("stereo calibration must contain exactly two cameras")
    if not factory or len(getattr(factory, "cameras", ())) != 2:
        raise ValueError("RealSense factory calibration is unavailable")
    for index, (expected, actual) in enumerate(zip(configured.cameras, factory.cameras)):
        if not isinstance(expected, KannalaBrandt4CameraModel) or not isinstance(actual, KannalaBrandt4CameraModel):
            raise ValueError("T265 realtime inference requires KANNALA_BRANDT4 intrinsics")
        for name in ("width", "height"):
            if int(getattr(expected, name)) != int(getattr(actual, name)):
                raise ValueError(f"calibration camera {index} {name} mismatch")
        arrays = (("f", expected.f, actual.f), ("c", expected.c, actual.c),
                  ("coeffs", expected.coeffs, actual.coeffs),
                  ("camera_to_world_xf", expected.camera_to_world_xf, actual.camera_to_world_xf))
        for name, left, right in arrays:
            a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
            if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                raise ValueError(f"calibration camera {index} {name} is non-finite or malformed")
            if not np.allclose(a, b, rtol=1e-4, atol=1e-3):
                raise ValueError(f"calibration camera {index} {name} mismatch")


def _input_frame(frame, calibration):
    from run_realtime_stereo import input_frame_from_stereo
    return input_frame_from_stereo(frame, calibration)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, help="T265 stereo calibration JSON")
    parser.add_argument("--yolo-model", default=None, help="Ultralytics OBB model path (overrides --model-choice)")
    parser.add_argument("--model-choice", choices=tuple(MODEL_CHOICES), default="pipeline2",
                        help="bundled model profile (default: pipeline2)")
    parser.add_argument("--max-frames", type=_positive_int, default=None)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--show-yolo-boxes", action="store_true",
                        help="draw YOLO OBBs on the preview (debug overlay; disabled by default)")
    parser.add_argument("--json-output", action="store_true", help="emit one JSON diagnostic record per frame")
    parser.add_argument("--gestures", action="store_true",
                        help="enable registered realtime gesture recognizers (registry is initially empty)")
    parser.add_argument("--swipe", action="store_true",
                        help="enable experimental head-stationary swipe recognition; implies --gestures")
    parser.add_argument("--swipe-motion-mode", choices=("palm20", "median5"), default=None,
                        help="override swipe motion estimator; requires --swipe")
    parser.add_argument("--swipe-config", default=None,
                        help="SwipeConfig JSON; requires --swipe (default assumes camera +X is user right)")
    parser.add_argument("--search-interval", type=_positive_int, default=10)
    parser.add_argument("--verify-interval", type=_positive_int, default=30)
    parser.add_argument("--anomalies", type=_positive_int, default=3)
    parser.add_argument("--margin", type=float, default=1.4)
    parser.add_argument("--min-num-crops", type=_positive_int, default=2)
    parser.add_argument("--realsense-fps", type=_positive_int, default=30)
    parser.add_argument("--exposure-us", type=float, default=None)
    parser.add_argument("--gain", type=float, default=None)
    return parser


def _positive_int(value: Any) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if result <= 0 or str(value).strip() != str(result):
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _make_runtime(args, calibration):
    from lib.models.model_loader import load_pretrained_model
    from run_realtime_stereo import load_generic_hand_model
    root = str(Path(__file__).resolve().parent)
    hand_model = load_generic_hand_model(root)
    tracker = HandTracker(load_pretrained_model(str(Path(root) / "pretrained_models" / "pretrained_weights.torch")), HandTrackerOpts())
    detector = YoloObbDetector(args.yolo_model)
    bootstrap = YoloStereoBootstrap(margin=args.margin, output_size=tuple(map(int, tracker._input_size)))
    runtime = ReplayRuntime(
        detector, bootstrap,
        YoloTrackingCoordinator(args.search_interval, args.verify_interval, args.anomalies),
        tracker, hand_model, calibration, _input_frame,
        tuple(calibration.camera_angles), args.min_num_crops,
    )
    def watchdog(detections, observation, frame):
        if not observation or not observation.get("projected") or not observation.get("obbs"):
            return False, "missing_projection_observations"
        sizes = {0: (frame.left.shape[1], frame.left.shape[0]), 1: (frame.right.shape[1], frame.right.shape[0])}
        m = evaluate_watchdog(observation["projected"], observation["obbs"], image_size=sizes)
        return m.valid, m.reason
    runtime.watchdog_fn = watchdog
    return runtime


def _preview(frame, runtime, result, fps, *, show_yolo_boxes=False):
    input_frame = _input_frame(frame, runtime.calibration)
    landmarks = {}
    for hand, pose in result.tracked_hands.items():
        value = _landmarks_for_pose(runtime.hand_model, pose, int(hand))
        if value is not None:
            landmarks[int(hand)] = value
    counts = {h: 1 for h in landmarks}
    # FrameResult exposes only displayable poses/seeds; include accepted seeds
    # in labels while never deriving landmark overlays from them.
    public_hands = set(int(hand) for hand in result.tracked_hands) | set(int(hand) for hand in result.seeds)
    states = {hand: str(runtime.coordinator.get_state(hand).value if hasattr(runtime.coordinator.get_state(hand), "value") else runtime.coordinator.get_state(hand)) for hand in public_hands}
    roi_sources = {hand: ("yolo" if hand in result.seeds else "previous_pose") for hand in public_hands}
    image = make_preview_image(frame, input_frame, counts, landmark_sets=landmarks,
                               tracking_mode="yolo-obb", fps=fps)
    if show_yolo_boxes:
        # Overlay detector polygons only for the explicit diagnostic view. The
        # detector still runs and supplies the tracking/ROI state either way.
        views = render_yolo_detections([frame.left, frame.right], result.detections,
                                       detection_frame=result.detection_ran,
                                       states=states, roi_sources=roi_sources,
                                       associations=getattr(result, "associated_obbs", {}))
        for offset, view in ((0, views[0]), (frame.left.shape[1], views[1])):
            if view.ndim == 2:
                view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
            h, w = view.shape[:2]
            image[:h, offset:offset + w] = np.maximum(image[:h, offset:offset + w], view)
    return image


def run_capture_loop(capture, runtime, *, max_frames=None, preview=False, json_output=False,
                     show_yolo_boxes=False, gesture_engine=None, on_gesture_result=None):
    records = []
    started = time.perf_counter()
    try:
        gesture_adapter = None
        if gesture_engine is not None:
            from lib.gestures.tracking_adapter import TrackingAdapter
            gesture_adapter = TrackingAdapter()
            gesture_engine.reset()
        elif on_gesture_result is not None:
            raise ValueError("on_gesture_result requires gesture_engine")
        iterator = capture.frames()
        if max_frames is not None:
            iterator = itertools.islice(iterator, max_frames)
        for index, frame in enumerate(iterator):
            if frame.left.shape != (800, 848) or frame.right.shape != (800, 848):
                raise ValueError("RealSense native fisheye frames must be exactly 848x800")
            result = process_frame(runtime, index, frame)
            gestures = None
            if gesture_adapter is not None:
                # StereoFrame uses capture-clock seconds, not processing FPS.
                gesture_frame = gesture_adapter.from_result(
                    result, timestamp_s=(frame.left_time + frame.right_time) / 2.0)
                gestures = gesture_engine.update(gesture_frame)
                if on_gesture_result is not None:
                    on_gesture_result(gestures)
            if json_output:
                record = result.to_jsonable()
                if gestures is not None:
                    record["gestures"] = gestures.to_jsonable()
                records.append(record)
                print(json.dumps(record, sort_keys=True, allow_nan=False))
            if preview:
                image = _preview(frame, runtime, result,
                                 (index + 1) / max(time.perf_counter() - started, 1e-9),
                                 show_yolo_boxes=show_yolo_boxes)
                cv2.imshow("YOLO OBB UmeTrack realtime", image)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    cv2.imwrite("yolo_umetrack_realtime.png", image)
                if key == ord("r"):
                    if gesture_adapter is not None:
                        gesture_adapter.reset()
                        gesture_engine.reset()
                    runtime.previous_poses.clear()
                    runtime.displayable_hands.clear()
                    for name in ("projection_observations", "previous_landmarks", "suspect_hands", "force_detect_hands",
                                 "pose_health_reasons", "early_seed_status"):
                        value = getattr(runtime, name, None)
                        if hasattr(value, "clear"):
                            value.clear()
                    if hasattr(runtime.tracker, "reset_history"):
                        runtime.tracker.reset_history([0, 1])
                    for hand in (0, 1):
                        if hasattr(runtime.coordinator, "mark_absent"):
                            runtime.coordinator.mark_absent(hand)
        return records
    finally:
        try:
            capture.close()
        finally:
            if preview:
                cv2.destroyAllWindows()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if (args.swipe_config or args.swipe_motion_mode) and not args.swipe:
        raise ValueError("swipe configuration options require --swipe")
    swipe_config = None
    if args.swipe:
        from lib.gestures.recognizers.swipe import SwipeConfig
        swipe_config = SwipeConfig.load(args.swipe_config)
        if args.swipe_motion_mode:
            from dataclasses import replace
            swipe_config = replace(swipe_config, motion_mode=args.swipe_motion_mode)
    args.yolo_model = resolve_model_path(args.yolo_model, args.model_choice)
    if not Path(args.calibration).is_file():
        raise FileNotFoundError(args.calibration)
    if not Path(args.yolo_model).is_file():
        raise FileNotFoundError(args.yolo_model)
    calibration = load_stereo_calibration(args.calibration)
    capture = None
    loop_started = False
    try:
        capture = RealSenseStereoCapture(stream="infrared", width=848, height=800,
                                         fps=args.realsense_fps, exposure_us=args.exposure_us, gain=args.gain)
        _validate_calibration(calibration, capture.calibration)
        runtime = _make_runtime(args, calibration)
        gesture_engine = None
        if args.gestures or args.swipe:
            from lib.gestures.registry import build_gesture_engine
            gesture_engine = build_gesture_engine(swipe_config=swipe_config)
        loop_started = True
        run_capture_loop(capture, runtime, max_frames=args.max_frames,
                         preview=args.preview, json_output=args.json_output,
                         show_yolo_boxes=args.show_yolo_boxes, gesture_engine=gesture_engine)
    except Exception:
        if capture is not None and not loop_started:
            capture.close()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
