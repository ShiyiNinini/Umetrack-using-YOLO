from pathlib import Path
import tempfile
import unittest
import sys
import types
import json
from unittest.mock import patch

import cv2
import numpy as np

from lib.realtime.capture import StereoVideoCapture
from run_yolo_obb_umetrack_replay import ReplayRuntime, FrameResult, build_parser, process_frame, _build_projection_observations, _validate_seed_payload, _validate_tracking
from lib.realtime.yolo_state import PoseHealthMeasurement


class FakeVideoCapture:
    def __init__(
        self,
        frames,
        *,
        width=848,
        height=800,
        fps=30.0,
        frame_count=None,
        opened=True,
    ):
        self.frames = list(frames)
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_count = len(self.frames) if frame_count is None else frame_count
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        values = {
            cv2.CAP_PROP_FRAME_WIDTH: self.width,
            cv2.CAP_PROP_FRAME_HEIGHT: self.height,
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
        }
        return values[prop]

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True
        self.opened = False


class StereoVideoCaptureTests(unittest.TestCase):
    def write_mjpg_video(self, path, intensities, fps):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (848, 800)
        )
        if not writer.isOpened():
            self.fail(f"Could not open MJPG AVI writer for {path}")
        try:
            for intensity in intensities:
                image = np.full((800, 848, 3), intensity, dtype=np.uint8)
                writer.write(image)
        finally:
            writer.release()

    def test_replays_real_mjpg_videos_in_order_with_file_timestamps(self):
        fps = 10.0
        left_intensities = [20, 100, 220]
        right_intensities = [40, 140, 240]
        with tempfile.TemporaryDirectory() as temp_dir:
            left_path = Path(temp_dir) / "left.avi"
            right_path = Path(temp_dir) / "right.avi"
            self.write_mjpg_video(left_path, left_intensities, fps)
            self.write_mjpg_video(right_path, right_intensities, fps)

            capture = StereoVideoCapture(left_path, right_path)
            try:
                frames = list(capture.frames())
            finally:
                capture.close()

        self.assertEqual(len(frames), 3)
        self.assertEqual([frame.left.shape for frame in frames], [(800, 848)] * 3)
        self.assertEqual([frame.right.shape for frame in frames], [(800, 848)] * 3)
        self.assertEqual(
            [int(frame.left.mean()) for frame in frames], left_intensities
        )
        self.assertEqual(
            [int(frame.right.mean()) for frame in frames], right_intensities
        )
        self.assertEqual([frame.left_time for frame in frames], [0.0, 0.1, 0.2])
        self.assertEqual([frame.right_time for frame in frames], [0.0, 0.1, 0.2])

    def test_emits_native_synchronized_grayscale_pairs_with_equal_timestamps(self):
        left = FakeVideoCapture([np.full((800, 848, 3), 10, dtype=np.uint8)])
        right = FakeVideoCapture([np.full((800, 848, 3), 20, dtype=np.uint8)])

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            capture = StereoVideoCapture("left.mp4", "right.mp4")
            frame = next(capture.frames())

        self.assertEqual(frame.left.shape, (800, 848))
        self.assertEqual(frame.right.shape, (800, 848))
        self.assertEqual(frame.left.dtype, np.uint8)
        self.assertEqual(frame.right.dtype, np.uint8)
        self.assertTrue(np.all(frame.left == 10))
        self.assertTrue(np.all(frame.right == 20))
        self.assertEqual(frame.left_time, 0.0)
        self.assertEqual(frame.right_time, 0.0)

    def test_close_releases_both_video_resources(self):
        left = FakeVideoCapture([])
        right = FakeVideoCapture([])

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            capture = StereoVideoCapture("left.mp4", "right.mp4")
            capture.close()

        self.assertTrue(left.released)
        self.assertTrue(right.released)


class ReplayRuntimeTests(unittest.TestCase):
    def test_runtime_exposes_displayable_hands_and_frame_associations(self):
        runtime = self.runtime(object(), object())
        self.assertEqual(runtime.displayable_hands, set())
        result = FrameResult(0, False)
        self.assertEqual(result.associated_obbs, {})

    class Coordinator:
        def __init__(self): self.calls = []; self.states = {0: "absent", 1: "absent"}
        def should_detect(self, index, tracked): self.calls.append((index, tracked)); return index == 0
        def seedable_hands(self): return {0, 1}
        def accept_seed(self, hand): self.states[hand] = "tracking"
        def mark_tracked(self, hand): self.states[hand] = "tracking"
        def mark_recovering(self, hand): self.states[hand] = "recovering"

    class Tracker:
        def __init__(self): self.gen_calls = 0; self.track_calls = 0; self.reset_calls = []
        def gen_crop_cameras(self, cameras, angles, model, poses, min_num_crops):
            self.gen_calls += 1
            return {h: {0: object(), 1: object()} for h in poses}
        def track_frame(self, frame, model, crops):
            self.track_calls += 1
            return type("R", (), {"hand_poses": dict(crops)})()
        def reset_history(self, hands): self.reset_calls.append(hands)

    def runtime(self, detector, bootstrap):
        return ReplayRuntime(detector, bootstrap, self.Coordinator(), self.Tracker(), object(), object(), lambda f, c: f)

    def test_parser_defaults(self):
        args = build_parser().parse_args(["--left-video", "l", "--right-video", "r", "--calibration", "c", "--output", "o", "--json-output", "j"])
        self.assertIsNone(args.model)
        self.assertEqual(args.model_choice, "pipeline2")
        self.assertEqual((args.min_num_crops, args.search_interval, args.verify_interval, args.anomalies, args.margin), (2, 10, 30, 3, 1.4))
        self.assertIsNone(args.max_frames)

    def test_parser_max_frames_requires_positive_integer(self):
        base = ["--left-video", "l", "--right-video", "r", "--calibration", "c", "--output", "o", "--json-output", "j"]
        self.assertEqual(build_parser().parse_args(base + ["--max-frames", "4"]).max_frames, 4)
        for value in ("0", "-1", "1.5", "nope"):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit):
                    build_parser().parse_args(base + ["--max-frames", value])

    def test_yolo_runs_once_then_not_on_unscheduled_frame(self):
        detector = type("D", (), {"calls": 0, "detect": lambda s, f: setattr(s, "calls", s.calls + 1) or []})()
        bootstrap = type("B", (), {"seed": lambda s, f, d, p: {}})()
        runtime = self.runtime(detector, bootstrap)
        view = type("V", (), {"camera": object(), "camera_angle": 0.0})()
        frame = type("F", (), {"left": np.zeros((800, 848), np.uint8), "right": np.zeros((800, 848), np.uint8), "views": [view, view]})()
        process_frame(runtime, 0, frame)
        process_frame(runtime, 1, frame)
        self.assertEqual(detector.calls, 1)
        self.assertEqual(runtime.tracker.track_calls, 2)

    def test_reports_exact_frame_when_right_side_ends_early(self):
        image = np.zeros((800, 848), dtype=np.uint8)
        left = FakeVideoCapture([image, image])
        right = FakeVideoCapture([image])

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            capture = StereoVideoCapture("left.mp4", "right.mp4", strict_frame_count=False)
            frames = capture.frames()
            next(frames)
            with self.assertRaisesRegex(RuntimeError, r"right.*frame 1"):
                next(frames)

    def test_reports_exact_frame_when_left_side_ends_early(self):
        image = np.zeros((800, 848), dtype=np.uint8)
        left = FakeVideoCapture([image])
        right = FakeVideoCapture([image, image])

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            capture = StereoVideoCapture("left.mp4", "right.mp4", strict_frame_count=False)
            frames = capture.frames()
            next(frames)
            with self.assertRaisesRegex(RuntimeError, r"left.*frame 1"):
                next(frames)

    def test_normal_simultaneous_eof_does_not_error(self):
        image = np.zeros((800, 848), dtype=np.uint8)
        left = FakeVideoCapture([image])
        right = FakeVideoCapture([image])

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            capture = StereoVideoCapture("left.mp4", "right.mp4")
            self.assertEqual(len(list(capture.frames())), 1)

    def test_strict_mode_rejects_both_streams_ending_before_reported_count(self):
        left = FakeVideoCapture([], frame_count=3)
        right = FakeVideoCapture([], frame_count=3)

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            capture = StereoVideoCapture("left.mp4", "right.mp4")
            with self.assertRaisesRegex(RuntimeError, r"both streams failed early.*frame 0"):
                next(capture.frames())

    def test_rejects_size_mismatch(self):
        left = FakeVideoCapture([], width=848, height=800)
        right = FakeVideoCapture([], width=640, height=480)

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            with self.assertRaisesRegex(ValueError, r"848x800.*640x480"):
                StereoVideoCapture("left.mp4", "right.mp4")

        self.assertTrue(left.released)
        self.assertTrue(right.released)

    def test_rejects_fps_mismatch(self):
        left = FakeVideoCapture([], fps=30.0)
        right = FakeVideoCapture([], fps=29.0)

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            with self.assertRaisesRegex(ValueError, r"30.0.*29.0"):
                StereoVideoCapture("left.mp4", "right.mp4")

    def test_rejects_nonfinite_fps(self):
        for fps in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(fps=fps):
                left = FakeVideoCapture([], fps=fps)
                right = FakeVideoCapture([], fps=fps)

                with patch(
                    "lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]
                ):
                    with self.assertRaisesRegex(ValueError, "FPS"):
                        StereoVideoCapture("left.mp4", "right.mp4")

    def test_rejects_reported_frame_count_mismatch_when_strict(self):
        left = FakeVideoCapture([], frame_count=12)
        right = FakeVideoCapture([], frame_count=11)

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            with self.assertRaisesRegex(ValueError, r"12.*11"):
                StereoVideoCapture("left.mp4", "right.mp4")

    def test_closes_both_captures_when_a_video_cannot_open(self):
        left = FakeVideoCapture([])
        right = FakeVideoCapture([], opened=False)

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            with self.assertRaisesRegex(RuntimeError, r"right video.*right.mp4"):
                StereoVideoCapture("left.mp4", "right.mp4")

        self.assertTrue(left.released)
        self.assertTrue(right.released)


class ReplayMatrixTests(unittest.TestCase):
    class Cam:
        width = 848; height = 800
        def world_to_eye(self, points): return np.asarray(points, dtype=float) + np.array([0, 0, 1000.0])
        def eye_to_window(self, points): return np.asarray(points, dtype=float)[..., :2] + 200.0

    class Cal:
        def __init__(self): self.cameras = [ReplayMatrixTests.Cam(), ReplayMatrixTests.Cam()]

    class Coord:
        def __init__(self): self.states = {0: "tracking", 1: "absent"}; self.detects = 0; self.observes = []
        def should_detect(self, i, tracked): self.detects += 1; return i == 0
        def seedable_hands(self): return {0, 1}
        def get_state(self, h): return self.states[h]
        def accept_seed(self, h): self.states[h] = "tracking"
        def mark_tracked(self, h): self.states[h] = "tracking"
        def mark_recovering(self, h): self.states[h] = "recovering"
        def observe(self, h, valid, reason): self.observes.append((h, valid, reason))

    def frame(self):
        im = np.zeros((800, 848), np.uint8)
        views = [type("V", (), {"camera": self.Cam(), "camera_angle": 0.0})(), type("V", (), {"camera": self.Cam(), "camera_angle": 0.0})()]
        return type("F", (), {"left": im, "right": im, "views": views})()

    def runtime(self, outputs, seed_map):
        class D:
            calls = 0
            def detect(self, images): self.calls += 1; return []
        class B:
            def seed(self, frame, detections, previous): return seed_map
        class T:
            track_calls = 0; reset_calls = []
            def track_frame(self, frame, model, crops): self.track_calls += 1; return type("R", (), {"hand_poses": outputs.pop(0)})()
            def gen_crop_cameras(self, *a, **k): return {}
            def reset_history(self, h): self.reset_calls.append(h)
        return ReplayRuntime(D(), B(), self.Coord(), T(), object(), self.Cal(), lambda f, c: f)

    def pose(self):
        return type("P", (), {"landmarks": np.ones((21, 3), float)})()

    def test_join_both_directions_and_single_track_call(self):
        for initial, joined in [({0: self.pose()}, {0: self.pose(), 1: self.pose()}), ({1: self.pose()}, {0: self.pose(), 1: self.pose()})]:
            outputs = [initial, joined]
            seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4,2)), 1: np.zeros((4,2))}})()
            # This matrix test exercises tracker continuity; seed validation is
            # covered by the dedicated watchdog tests below.
            rt = self.runtime(outputs, {})
            # no calibrated projection for object crop fakes: verify tracking call contract only
            rt.calibration = self.Cal(); rt.coordinator.states = {0: "tracking" if 0 in initial else "absent", 1: "tracking" if 1 in initial else "absent"}
            rt.coordinator.should_detect = lambda i, tracked: i == 1
            process_frame(rt, 0, self.frame()); process_frame(rt, 1, self.frame())
            self.assertEqual(rt.tracker.track_calls, 2)

    def test_pose_health_forces_one_next_frame_and_preserves_json_diagnostics(self):
        rt = self.runtime([{0: self.pose(), 1: self.pose()}] * 4, {})
        rt.calibration = self.Cal()
        rt.coordinator.should_detect = lambda i, tracked: i in (0, 30)
        rt.pose_health_fn = lambda hand, *_: PoseHealthMeasurement(
            hand != 0, "ok" if hand else "wrist_jump_above_threshold",
            0.0, 1.0 if hand else 151.0, {0: 0.0, 1: 0.0})
        first = process_frame(rt, 0, self.frame())
        anomaly = process_frame(rt, 1, self.frame())
        forced = process_frame(rt, 2, self.frame())
        self.assertTrue(first.detection_ran)
        self.assertFalse(anomaly.detection_ran)
        self.assertEqual(rt.force_detect_hands, set())
        self.assertTrue(forced.detection_ran)
        self.assertEqual(anomaly.diagnostics["forced_detection_hands"], [])
        self.assertEqual(forced.diagnostics["forced_detection_hands"], [0])
        json.dumps(anomaly.to_jsonable(), allow_nan=False)
        self.assertEqual(rt.suspect_hands, {0})

    def test_success_diagnostics_are_strict_two_hand_public_records(self):
        rt = self.runtime([{0: self.pose(), 1: self.pose()}], {})
        rt.calibration = self.Cal()
        result = process_frame(rt, 0, self.frame())
        payload = result.to_jsonable()
        self.assertEqual(set(payload["diagnostics"]["hands"]), {"0", "1"})
        for hand in payload["diagnostics"]["hands"].values():
            self.assertEqual(set(hand), {"tracked", "landmarks", "raw", "decision",
                                         "pose_health_reason", "lifecycle", "anomaly_streak", "suspect"})
            self.assertIsInstance(hand["anomaly_streak"], int)
            self.assertGreaterEqual(hand["anomaly_streak"], 0)
            self.assertFalse(hand["suspect"])
        json.dumps(payload, allow_nan=False)

    def test_malformed_coordinator_diagnostics_reject_before_processing_mutation(self):
        for kind, value in (("lifecycle", "BROKEN"), ("streak", -1), ("streak", True), ("streak", 1.5)):
            with self.subTest(kind=kind, value=value):
                rt = self.runtime([{0: self.pose(), 1: self.pose()}], {})
                rt.calibration = self.Cal()
                rt.coordinator.should_detect = lambda _i, _tracked: True
                rt.force_detect_hands = {0}
                rt.previous_poses = {0: self.pose()}
                rt.displayable_hands = {0}
                rt.projection_observations = {0: {"old": True}}
                rt.suspect_hands = {0}
                rt.pose_health_reasons = {0: "old"}
                rt.early_seed_status = {0: "old"}
                rt.coordinator.anomaly_streaks = {0: 0, 1: 0}
                if kind == "lifecycle":
                    original = rt.coordinator.get_state
                    rt.coordinator.get_state = lambda hand, original=original: value if hand == 0 else original(hand)
                else:
                    rt.coordinator.anomaly_streaks[0] = value
                before = (list(rt.frame_results), {h: id(v) for h, v in rt.previous_poses.items()}, set(rt.displayable_hands),
                          dict(rt.projection_observations), set(rt.suspect_hands), set(rt.force_detect_hands),
                          dict(rt.pose_health_reasons), dict(rt.early_seed_status),
                          dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                          list(rt.tracker.reset_calls), rt.detector.calls, rt.tracker.track_calls)
                with self.assertRaises(ValueError):
                    process_frame(rt, 0, self.frame())
                after = (list(rt.frame_results), {h: id(v) for h, v in rt.previous_poses.items()}, set(rt.displayable_hands),
                         dict(rt.projection_observations), set(rt.suspect_hands), set(rt.force_detect_hands),
                         dict(rt.pose_health_reasons), dict(rt.early_seed_status),
                         dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                         list(rt.tracker.reset_calls), rt.detector.calls, rt.tracker.track_calls)
                self.assertEqual(after, before)

    def test_dynamic_coordinator_diagnostics_are_read_once(self):
        rt = self.runtime([{0: self.pose(), 1: self.pose()}], {})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.coordinator.should_detect = lambda _i, _tracked: False
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.displayable_hands = {0, 1}
        calls = []
        def dynamic_state(hand):
            calls.append(hand)
            return "tracking" if len(calls) <= 2 else "BROKEN"
        rt.coordinator.get_state = dynamic_state
        result = process_frame(rt, 0, self.frame())
        self.assertEqual(calls, [0, 1])
        self.assertEqual(result.to_jsonable()["diagnostics"]["hands"]["0"]["lifecycle"], "tracking")
        self.assertEqual(result.to_jsonable()["diagnostics"]["hands"]["1"]["lifecycle"], "tracking")

    def test_real_coordinator_diagnostics_match_each_committed_transition(self):
        from lib.realtime.yolo_state import YoloTrackingCoordinator, HandLifecycle

        rt = self.runtime([{0: self.pose(), 1: self.pose()}] * 3, {})
        rt.calibration = self.Cal()
        rt.coordinator = YoloTrackingCoordinator(search_interval=1, verify_interval=1, max_anomalies=2)
        rt.coordinator.should_detect = lambda _i, _tracked: True
        corners = np.array([[190, 190], [210, 190], [210, 210], [190, 210]], float)

        def assert_invariant(result):
            hands = result.to_jsonable()["diagnostics"]["hands"]
            for hand in (0, 1):
                expected = rt.coordinator.get_state(hand).value
                self.assertEqual(hands[str(hand)]["lifecycle"], expected)
                self.assertEqual(hands[str(hand)]["anomaly_streak"], rt.coordinator.anomaly_streaks[hand])

        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs",
                   return_value={0: {0: corners, 1: corners}, 1: {0: corners, 1: corners}}):
            assert_invariant(process_frame(rt, 0, self.frame()))  # valid observe -> tracking/0
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value={}):
            assert_invariant(process_frame(rt, 1, self.frame()))  # invalid below threshold -> tracking/1
            assert_invariant(process_frame(rt, 2, self.frame()))  # threshold -> recovering/2

        rt2 = self.runtime([{}], {})
        rt2.calibration = self.Cal()
        rt2.coordinator = YoloTrackingCoordinator(search_interval=1, verify_interval=1, max_anomalies=2)
        rt2.coordinator.states = {0: HandLifecycle.TRACKING, 1: HandLifecycle.TRACKING}
        rt2.previous_poses = {0: self.pose(), 1: self.pose()}
        rt2.displayable_hands = {0, 1}
        rt2.coordinator.should_detect = lambda _i, _tracked: False
        result = process_frame(rt2, 0, self.frame())
        hands = result.to_jsonable()["diagnostics"]["hands"]
        self.assertEqual({hands[str(h)]["lifecycle"] for h in (0, 1)}, {"absent"})
        self.assertEqual({hands[str(h)]["anomaly_streak"] for h in (0, 1)}, {0})

    def test_two_hand_cadence_remains_zero_thirty_sixty(self):
        rt = self.runtime([{0: self.pose(), 1: self.pose()}] * 61, {})
        rt.calibration = object()
        rt.coordinator.should_detect = lambda i, tracked: i % 30 == 0
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.displayable_hands = {0, 1}
        detected = []
        for index in range(61):
            result = process_frame(rt, index, self.frame())
            if result.detection_ran:
                detected.append(index)
            # Keep both fake hands displayed so the cadence assertion exercises
            # the two-hand coordinator branch rather than hand-loss recovery.
            rt.displayable_hands = {0, 1}
        self.assertEqual(detected, [0, 30, 60])

    def test_only_lost_hand_reset(self):
        outputs = [{0: self.pose(), 1: self.pose()}, {0: self.pose()}]
        rt = self.runtime(outputs, {})
        rt.calibration = object()
        process_frame(rt, 0, self.frame()); process_frame(rt, 1, self.frame())
        self.assertEqual(rt.tracker.reset_calls, [[1]])

    def test_missing_tracker_hand_on_scheduled_frame_forces_next_frame(self):
        outputs = [{0: self.pose(), 1: self.pose()}, {1: self.pose()}]
        rt = self.runtime(outputs, {})
        rt.calibration = object()
        rt.coordinator.should_detect = lambda _i, _tracked: True
        process_frame(rt, 0, self.frame())
        process_frame(rt, 1, self.frame())
        self.assertEqual(rt.suspect_hands, {0})
        self.assertEqual(rt.force_detect_hands, {0})

    def test_forced_detector_failure_consumes_force_without_state_commit(self):
        class FailingDetector:
            calls = 0
            def detect(self, _images):
                self.calls += 1
                raise RuntimeError("detector failed")
        rt = self.runtime([{0: self.pose()}], {})
        rt.detector = FailingDetector()
        rt.calibration = object()
        rt.coordinator.should_detect = lambda _i, _tracked: False
        rt.force_detect_hands = {0}
        rt.previous_poses = {0: self.pose()}
        rt.displayable_hands = {0}
        before = (dict(rt.coordinator.states), set(rt.displayable_hands), dict(rt.previous_poses),
                  list(rt.tracker.reset_calls))
        with self.assertRaises(RuntimeError):
            process_frame(rt, 1, self.frame())
        self.assertEqual(rt.detector.calls, 1)
        self.assertEqual(rt.force_detect_hands, set())
        self.assertEqual((dict(rt.coordinator.states), set(rt.displayable_hands), dict(rt.previous_poses),
                          list(rt.tracker.reset_calls)), before)

    def test_forced_tracker_failure_consumes_force_and_reports_forced_ids(self):
        rt = self.runtime([{0: self.pose()}], {})
        rt.calibration = object()
        rt.coordinator.should_detect = lambda _i, _tracked: False
        rt.force_detect_hands = {0}
        rt.tracker.track_frame = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("tracker failed"))
        with self.assertRaises(RuntimeError):
            process_frame(rt, 1, self.frame())
        self.assertEqual(rt.force_detect_hands, set())
        self.assertEqual(rt.frame_results[-1].diagnostics["forced_detection_hands"], [0])

    def test_pre_detector_frame_validation_keeps_force_queued(self):
        class CountingDetector:
            calls = 0
            def detect(self, _images):
                self.calls += 1
                return []
        rt = self.runtime([{0: self.pose()}], {})
        rt.detector = CountingDetector()
        rt.calibration = self.Cal()
        rt.coordinator.should_detect = lambda _i, _tracked: False
        rt.force_detect_hands = {0}
        bad = self.frame()
        bad.left = np.zeros((799, 848), dtype=np.uint8)
        with self.assertRaises(ValueError):
            process_frame(rt, 1, bad)
        self.assertEqual(rt.detector.calls, 0)
        self.assertEqual(rt.force_detect_hands, {0})

    def test_pose_health_thresholds_and_each_view_trigger_forced_frame(self):
        cases = [
            (0.50, 150.0, False),
            (0.51, 1.0, True),
            (0.0, 151.0, True),
        ]
        for outside, jump, forced in cases:
            with self.subTest(outside=outside, jump=jump):
                rt = self.runtime([{0: self.pose()}] * 2, {})
                rt.calibration = self.Cal()
                rt.coordinator.should_detect = lambda _i, _tracked: False
                valid = outside <= 0.50 and jump <= 150.0
                rt.pose_health_fn = lambda _h, *_args, valid=valid, outside=outside, jump=jump: PoseHealthMeasurement(
                    valid, "ok" if valid else ("outside_ratio_above_threshold" if outside > .5 else "wrist_jump_above_threshold"),
                    outside, jump, {0: outside, 1: 0.0})
                process_frame(rt, 0, self.frame())
                process_frame(rt, 1, self.frame())
                self.assertEqual(bool(rt.force_detect_hands), forced)

    def test_pose_health_outside_ratio_in_view_one_forces(self):
        rt = self.runtime([{0: self.pose()}] * 2, {})
        rt.calibration = self.Cal()
        rt.coordinator.should_detect = lambda _i, _tracked: False
        rt.pose_health_fn = lambda *_args: PoseHealthMeasurement(
            False, "outside_ratio_above_threshold", .51, 0.0,
            {0: 0.0, 1: .51})
        process_frame(rt, 0, self.frame())
        process_frame(rt, 1, self.frame())
        self.assertEqual(rt.force_detect_hands, {0})

    def test_overlapping_association_is_irrelevant_on_healthy_tracking_frame(self):
        import run_yolo_obb_umetrack_replay as replay
        rt = self.runtime([{0: self.pose(), 1: self.pose()}] * 2, {})
        rt.calibration = self.Cal()
        rt.coordinator.should_detect = lambda _i, _tracked: True
        rt.watchdog_fn = lambda _d, _o, _f: (True, "ok")
        corners = np.array([[190, 190], [210, 190], [210, 210], [190, 210]], float)
        # Deliberately identical/overlapping stereo OBBs for both hands.
        associations = {
            hand: {0: corners.copy(), 1: corners.copy()} for hand in (0, 1)
        }
        with patch.object(replay, "_associate_current_obbs", return_value=associations) as associate:
            first = process_frame(rt, 0, self.frame())
            second = process_frame(rt, 1, self.frame())
        self.assertGreaterEqual(associate.call_count, 2)
        self.assertTrue(first.detection_ran)
        self.assertTrue(second.detection_ran)
        self.assertEqual(set(second.tracked_hands), {0, 1})
        self.assertEqual(rt.force_detect_hands, set())
        self.assertEqual(rt.suspect_hands, set())

    def test_repeated_suspect_anomaly_does_not_hot_loop(self):
        rt = self.runtime([{0: self.pose()}] * 4, {})
        rt.calibration = self.Cal()
        rt.coordinator.should_detect = lambda _i, _tracked: False
        rt.pose_health_fn = lambda *_args: PoseHealthMeasurement(False, "wrist_jump_above_threshold", 0.0, 151.0, {0: 0.0, 1: 0.0})
        process_frame(rt, 0, self.frame())
        first = process_frame(rt, 1, self.frame())
        self.assertTrue(rt.force_detect_hands)
        forced = process_frame(rt, 2, self.frame())
        self.assertTrue(forced.detection_ran)
        self.assertEqual(rt.force_detect_hands, set())
        process_frame(rt, 3, self.frame())
        self.assertEqual(rt.force_detect_hands, set())

    def test_missing_hand_anomaly_does_not_reset_or_hide_sibling(self):
        rt = self.runtime([{0: self.pose(), 1: self.pose()}, {1: self.pose()}], {})
        rt.calibration = object()
        rt.coordinator.should_detect = lambda _i, _tracked: False
        process_frame(rt, 0, self.frame())
        rt.displayable_hands = {0, 1}
        process_frame(rt, 1, self.frame())
        self.assertEqual(rt.suspect_hands, {0})
        self.assertIn(1, rt.previous_poses)
        self.assertIn(1, rt.displayable_hands)
        self.assertEqual(rt.tracker.reset_calls, [[0]])

    def test_successful_lost_hand_marks_absent_and_resets_once(self):
        outputs = [{0: self.pose(), 1: self.pose()}, {0: self.pose()}]
        rt = self.runtime(outputs, {})
        rt.calibration = object()
        marked_absent = []
        rt.coordinator.mark_absent = lambda hand: marked_absent.append(int(hand))
        rt.tracker.reset_calls = []
        process_frame(rt, 0, self.frame())
        process_frame(rt, 1, self.frame())
        self.assertEqual(marked_absent, [1])
        self.assertEqual(rt.tracker.reset_calls, [[1]])

    def test_invalid_seed_and_tracking_payloads_rejected(self):
        with self.assertRaises(ValueError): _validate_seed_payload(type("S", (), {"crop_cameras": {0: object()}})())
        with self.assertRaises(ValueError): _validate_tracking(type("R", (), {"hand_poses": {0: type("P", (), {"landmarks": np.full((21,3), np.nan)})()}})())

    def test_watchdog_only_detector_frames_and_diagnostics_have_both_hands(self):
        outputs = [{0: self.pose()}, {0: self.pose()}]
        rt = self.runtime(outputs, {})
        rt.calibration = self.Cal()
        calls = []
        rt.watchdog_fn = lambda d, obs, f: calls.append(obs) or (True, "ok")
        process_frame(rt, 0, self.frame()); second = process_frame(rt, 1, self.frame())
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(second.diagnostics["hands"]), {"0", "1"})

    def test_projection_observations_do_not_treat_other_hand_as_view_obb(self):
        rt = self.runtime([], {})
        corners = np.array([[10, 10], [20, 10], [20, 20], [10, 20]], float)
        detection = type("D", (), {"corners": corners})()

        observations = _build_projection_observations(
            rt, {0: self.pose()}, {1: {0: detection, 1: detection}}, self.frame()
        )

        self.assertEqual(observations[0]["obbs"], {})

    def test_main_writes_one_video_and_json_record_per_input_and_releases(self):
        import run_yolo_obb_umetrack_replay as replay
        class Capture:
            instances = []
            def __init__(self, *a): self._fps = 30.0; self.closed = False; self.reads = 0
            def frames(self):
                for _ in range(2):
                    self.reads += 1
                    yield self.frame()
            def frame(self):
                im = np.zeros((800, 848), np.uint8)
                return type("F", (), {"left": im, "right": im})()
            def close(self): self.closed = True; Capture.instances.append(self)
        class Writer:
            instances = []
            def __init__(self, *a): self.writes = 0; self.released = False; Writer.instances.append(self)
            def isOpened(self): return True
            def write(self, image): self.writes += 1; self.last_image = image
            def release(self): self.released = True
        result = type("R", (), {"detections": [], "detection_ran": False, "to_jsonable": lambda s: {"ok": 1}})()
        class Records:
            instance = None
            def __init__(self, *args, **kwargs): self.lines = []; self.closed = False; Records.instance = self
            def write(self, value): self.lines.append(value)
            def close(self): self.closed = True
        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td) / n for n in ("left", "right", "cal", "model")]
            for p in paths: p.touch()
            out, js = Path(td) / "out.mp4", Path(td) / "out.jsonl"
            fake_rt = types.ModuleType("run_realtime_stereo"); fake_rt.input_frame_from_stereo = lambda f, c: f; fake_rt.load_generic_hand_model = lambda root: object()
            fake_tracker = types.ModuleType("lib.tracker.tracker"); fake_tracker.HandTracker = type("HT", (), {"_input_size": (256, 256), "__init__": lambda s,*a: None}); fake_tracker.HandTrackerOpts = type("HO", (), {})
            fake_loader = types.ModuleType("lib.models.model_loader"); fake_loader.load_pretrained_model = lambda p: object()
            fake_overlay = types.ModuleType("lib.realtime.overlay"); fake_overlay.render_yolo_detections = lambda imgs, d, detection_frame=False: imgs
            import lib.tracker as tracker_package
            tracker_package.tracker = fake_tracker
            with patch.dict(sys.modules, {"run_realtime_stereo": fake_rt, "lib.tracker.tracker": fake_tracker, "lib.models.model_loader": fake_loader, "lib.realtime.overlay": fake_overlay}), patch.object(replay, "StereoVideoCapture", Capture), patch.object(replay.cv2, "VideoWriter", Writer), \
                 patch.object(replay, "process_frame", return_value=result), patch("pathlib.Path.open", side_effect=Records), patch("lib.realtime.calibration.load_stereo_calibration", return_value=type("C", (), {"camera_angles": [0., 0.]})()), \
                 patch.object(replay, "YoloObbDetector", return_value=object()), \
                 patch.object(replay, "YoloStereoBootstrap", return_value=object()), patch("lib.tracker.tracker.HandTracker"):
                common = ["--left-video", str(paths[0]), "--right-video", str(paths[1]), "--calibration", str(paths[2]), "--model", str(paths[3]), "--output", str(out), "--json-output", str(js)]
                self.assertEqual(replay.main(common + ["--max-frames", "1"]), 0)
                self.assertEqual(Writer.instances[-1].writes, 1)
                self.assertEqual(Writer.instances[-1].last_image.shape, (800, 1696, 3))
                self.assertEqual(len(Records.instance.lines), 1)
                self.assertEqual(Capture.instances[-1].reads, 1)
                self.assertTrue(Writer.instances[-1].released)
                self.assertTrue(Capture.instances[-1].closed); self.assertTrue(Records.instance.closed)
                self.assertEqual(replay.main(common + ["--max-frames", "5"]), 0)
            self.assertEqual(Writer.instances[-1].writes, 2); self.assertTrue(Writer.instances[-1].released)
            self.assertTrue(Capture.instances[-1].closed); self.assertTrue(Records.instance.closed)
            self.assertEqual(len(Records.instance.lines), 2)
            self.assertEqual(Capture.instances[-1].reads, 2)

    def test_main_releases_resources_when_frame_processing_raises(self):
        import run_yolo_obb_umetrack_replay as replay
        class Capture:
            instance = None
            def __init__(self, *a): self._fps = 30.; self.closed = False
            def frames(self): return iter([type("F", (), {"left": np.zeros((800,848), np.uint8), "right": np.zeros((800,848), np.uint8)})()])
            def close(self): self.closed = True; Capture.instance = self
        class Writer:
            instance = None
            def __init__(self, *a): Writer.instance = self; self.released = False
            def isOpened(self): return True
            def release(self): self.released = True
        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td) / n for n in ("left", "right", "cal", "model")]
            for p in paths: p.touch()
            out, js = Path(td) / "out.mp4", Path(td) / "out.jsonl"
            fake_rt = types.ModuleType("run_realtime_stereo"); fake_rt.input_frame_from_stereo = lambda f, c: f; fake_rt.load_generic_hand_model = lambda root: object()
            fake_tracker = types.ModuleType("lib.tracker.tracker"); fake_tracker.HandTracker = type("HT", (), {"_input_size": (256, 256), "__init__": lambda s,*a: None}); fake_tracker.HandTrackerOpts = type("HO", (), {})
            fake_loader = types.ModuleType("lib.models.model_loader"); fake_loader.load_pretrained_model = lambda p: object()
            records = type("Records", (), {"closed": False, "write": lambda s, v: None, "close": lambda s: setattr(s, "closed", True)})()
            fake_overlay = types.ModuleType("lib.realtime.overlay"); fake_overlay.render_yolo_detections = lambda imgs, d, detection_frame=False: imgs
            import lib.tracker as tracker_package
            tracker_package.tracker = fake_tracker
            with patch.dict(sys.modules, {"run_realtime_stereo": fake_rt, "lib.tracker.tracker": fake_tracker, "lib.models.model_loader": fake_loader, "lib.realtime.overlay": fake_overlay}), patch.object(replay, "StereoVideoCapture", Capture), patch.object(replay.cv2, "VideoWriter", Writer), patch("pathlib.Path.open", return_value=records), patch.object(replay, "process_frame", side_effect=RuntimeError("boom")), \
                 patch("lib.realtime.calibration.load_stereo_calibration", return_value=type("C", (), {"camera_angles": [0., 0.]})()), patch.object(replay, "YoloObbDetector", return_value=object()), patch.object(replay, "YoloStereoBootstrap", return_value=object()), patch("lib.tracker.tracker.HandTracker"):
                with self.assertRaisesRegex(RuntimeError, "boom"): replay.main(["--left-video", str(paths[0]), "--right-video", str(paths[1]), "--calibration", str(paths[2]), "--model", str(paths[3]), "--output", str(out), "--json-output", str(js)])
            self.assertTrue(Writer.instance.released)
            self.assertTrue(Capture.instance.closed); self.assertTrue(records.closed)

    def test_frame_result_serializes_projection_arrays(self):
        import json
        result = FrameResult(0, True, diagnostics={"hands": {"0": {"raw": {0: {"points": np.zeros((21, 2))}}}}})
        payload = json.dumps(result.to_jsonable(), allow_nan=False)
        self.assertIn("points", payload)

    def test_frame_result_serializes_numpy_scalars_at_boundary(self):
        import json
        result = FrameResult(
            np.int64(7),
            np.bool_(True),
            tracked_hands={np.int64(0): object()},
            seeds={np.int64(1): object()},
            diagnostics={"score": np.float64(0.5), "raw": {np.int64(2): np.int64(3)}},
        )
        payload = result.to_jsonable()
        self.assertEqual(json.loads(json.dumps(payload, allow_nan=False))["frame_index"], 7)
        self.assertEqual(payload["tracked_hands"], [0])
        self.assertEqual(payload["seeded_hands"], [1])
        self.assertEqual(payload["diagnostics"]["raw"]["2"], 3)

    def test_frame_result_rejects_nonfinite_and_unsupported_diagnostics(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            FrameResult(0, True, diagnostics={"score": np.float64(np.nan)}).to_jsonable()
        with self.assertRaisesRegex(TypeError, "unsupported"):
            FrameResult(0, True, diagnostics={"raw": object()}).to_jsonable()

    def test_tracked_hand_verification_without_seed_uses_real_watchdog_and_stays_tracking(self):
        from lib.realtime.yolo_state import evaluate_watchdog
        outputs = [{0: self.pose()}]
        rt = self.runtime(outputs, {})
        rt.calibration = self.Cal()
        points = np.array([[190,190],[210,190],[210,210],[190,210]] + [[200,200]]*17, float)
        obb = np.array([[190, 190], [210, 190], [210, 210], [190, 210]], float)
        seen = []
        def watchdog(_detections, observation, _frame):
            seen.append(evaluate_watchdog({0: points, 1: points}, {0: obb, 1: obb}, image_size={0: (848, 800), 1: (848, 800)}))
            return seen[-1].valid, seen[-1].reason
        rt.watchdog_fn = watchdog
        process_frame(rt, 0, self.frame())
        self.assertEqual(len(seen), 1); self.assertEqual(rt.coordinator.states[0], "tracking")

    def test_depth_consistency_rejects_excessive_and_nonfinite_values(self):
        class FarCam(self.Cam):
            def __init__(self, offset): self.offset = offset
            def world_to_eye(self, points): return np.asarray(points, float) + np.array([0, 0, self.offset])
        for offset in (1000.0, float("nan")):
            rt = self.runtime([{0: self.pose()}], {})
            rt.calibration = type("C", (), {"cameras": [FarCam(0.0), FarCam(offset)]})()
            with self.assertRaises(ValueError): process_frame(rt, 0, self.frame())

    def test_mismatching_watchdog_obb_invalidates_only_one_hand(self):
        from lib.realtime.yolo_state import evaluate_watchdog
        points = np.array([[190,190],[210,190],[210,210],[190,210]] + [[200,200]]*17, float)
        good = np.array([[190, 190], [210, 190], [210, 210], [190, 210]], float)
        bad = good + 400.0
        first = evaluate_watchdog({0: points, 1: points}, {0: good, 1: good}, image_size={0: (848, 800), 1: (848, 800)})
        second = evaluate_watchdog({0: points, 1: points}, {0: good, 1: bad}, image_size={0: (848, 800), 1: (848, 800)})
        self.assertTrue(first.valid); self.assertFalse(second.valid)

    def test_associated_obbs_feed_actual_watchdog_measurement(self):
        import run_yolo_obb_umetrack_replay as replay
        from lib.realtime.yolo_state import evaluate_watchdog
        good = np.array([[190,190],[210,190],[210,210],[190,210]], float)
        left = type("D", (), {"corners": good})(); right = type("D", (), {"corners": good})()
        pair = type("Pair", (), {"left": left, "right": right})()
        rt = self.runtime([{}], {})
        with patch.object(replay, "associate_stereo_detections", return_value=(pair,)), patch.object(replay, "assign_hand_identities", return_value=((0, pair),)):
            obbs = replay._associate_current_obbs(rt, [[left], [right]], {})
        measurement = evaluate_watchdog({0: good, 1: good}, {v: d.corners for v, d in obbs[0].items()}, image_size={0: (848,800), 1: (848,800)})
        self.assertTrue(measurement.valid)

    def test_frame_result_associations_are_jsonable_and_hand_scoped(self):
        import json
        corners = np.array([[1, 1], [3, 1], [3, 3], [1, 3]], float)
        left = type("D", (), {"corners": corners})()
        right = type("D", (), {"corners": corners})()
        result = FrameResult(0, True, tracked_hands={0: object()},
                             associated_obbs={0: {0: left, 1: right}})
        payload = result.to_jsonable()
        self.assertEqual(set(payload["associated_obbs"]), {"0"})
        json.dumps(payload, allow_nan=False)

    def test_invalid_detector_verifications_accumulate_until_recovering(self):
        from lib.realtime.yolo_state import YoloTrackingCoordinator, HandLifecycle
        outputs = [{0: self.pose()}, {0: self.pose()}, {0: self.pose()}]
        rt = self.runtime(outputs, {})
        rt.coordinator = YoloTrackingCoordinator(search_interval=1, verify_interval=1, max_anomalies=3)
        rt.calibration = self.Cal()
        rt.watchdog_fn = lambda _d, _o, _f: (False, "iou_below_threshold")
        for index in range(3):
            result = process_frame(rt, index, self.frame())
            if index < 2:
                self.assertNotIn(0, result.tracked_hands)
                self.assertIn(0, rt.previous_poses)
            else:
                self.assertNotIn(0, rt.previous_poses)
        self.assertEqual(rt.coordinator.get_state(0), HandLifecycle.RECOVERING)
        self.assertEqual(rt.coordinator.anomaly_streaks[0], 3)
        self.assertEqual(rt.tracker.reset_calls, [[0]])

    def test_hidden_grace_pose_stays_hidden_on_tracking_only_frame(self):
        outputs = [{0: self.pose()}, {0: self.pose()}, {0: self.pose()}]
        rt = self.runtime(outputs, {})
        rt.calibration = self.Cal()
        rt.coordinator.should_detect = lambda i, tracked: i in (0, 1)
        i_state = [True, False]
        def watchdog(_d, _o, _f):
            valid = i_state.pop(0)
            return valid, "ok" if valid else "iou_below_threshold"
        rt.watchdog_fn = watchdog
        process_frame(rt, 0, self.frame())
        invalid = process_frame(rt, 1, self.frame())
        hidden = process_frame(rt, 2, self.frame())
        self.assertNotIn(0, invalid.tracked_hands)
        self.assertNotIn(0, hidden.tracked_hands)
        self.assertIn(0, rt.previous_poses)

    def test_should_detect_receives_only_displayable_previous_ids(self):
        rt = self.runtime([{0: self.pose(), 1: self.pose()}], {})
        rt.calibration = self.Cal()
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.displayable_hands = {1}
        seen = []
        rt.coordinator.should_detect = lambda i, tracked: seen.append(list(tracked)) or True
        process_frame(rt, 0, self.frame())
        self.assertEqual(seen, [[1]])

    def test_missing_association_hides_even_when_watchdog_says_valid(self):
        rt = self.runtime([{0: self.pose()}], {})
        rt.calibration = self.Cal()
        rt.watchdog_fn = lambda _d, _o, _f: (True, "ok")
        result = process_frame(rt, 0, self.frame())
        self.assertNotIn(0, result.tracked_hands)
        self.assertIsNone(result.diagnostics["hands"]["0"]["landmarks"])
        self.assertIn(0, rt.previous_poses)

    def test_missing_association_hides_without_watchdog_callback(self):
        rt = self.runtime([{0: self.pose()}], {})
        rt.calibration = self.Cal()
        result = process_frame(rt, 0, self.frame())
        self.assertNotIn(0, result.tracked_hands)
        self.assertIn(0, rt.previous_poses)

    def test_valid_reverification_restores_display_and_scopes_associations(self):
        import run_yolo_obb_umetrack_replay as replay
        outputs = [{0: self.pose()}] * 3
        rt = self.runtime(outputs, {})
        rt.calibration = self.Cal()
        rt.coordinator.should_detect = lambda i, tracked: True
        corners = np.array([[190, 190], [210, 190], [210, 210], [190, 210]], float)
        associations = {0: {0: corners, 1: corners}}
        decisions = iter([(True, "ok"), (False, "iou_below_threshold"), (True, "ok")])
        rt.watchdog_fn = lambda _d, _o, _f: next(decisions)
        with patch.object(replay, "_associate_current_obbs", return_value=associations):
            first = process_frame(rt, 0, self.frame())
            invalid = process_frame(rt, 1, self.frame())
            rt.suspect_hands = {0}
            rt.force_detect_hands = {0}
            restored = process_frame(rt, 2, self.frame())
        self.assertEqual(set(first.associated_obbs), {0})
        self.assertNotIn(0, invalid.tracked_hands)
        self.assertEqual(invalid.associated_obbs, {})
        self.assertIn(0, restored.tracked_hands)
        self.assertNotIn(0, rt.suspect_hands)
        self.assertNotIn(0, rt.force_detect_hands)
        self.assertEqual(set(restored.associated_obbs), {0})
        self.assertEqual(set(restored.associated_obbs[0]), {0, 1})

    def test_real_coordinator_purges_only_failed_hand_once(self):
        from lib.realtime.yolo_state import YoloTrackingCoordinator, HandLifecycle
        import run_yolo_obb_umetrack_replay as replay
        rt = self.runtime([{0: self.pose(), 1: self.pose()}] * 3, {})
        rt.calibration = self.Cal()
        rt.coordinator = YoloTrackingCoordinator(1, 1, 3)
        rt.coordinator.states = {0: HandLifecycle.TRACKING, 1: HandLifecycle.TRACKING}
        rt.displayable_hands = {0, 1}
        corners = np.array([[190, 190], [210, 190], [210, 210], [190, 210]], float)
        associations = {0: {0: corners, 1: corners}, 1: {0: corners, 1: corners}}
        calls = {0: 0, 1: 0}
        order = [0, 1] * 3
        def watchdog(_d, observation, _f):
            hand = order.pop(0)
            calls[hand] += 1
            valid = hand == 1
            return valid, "ok" if valid else "iou_below_threshold"
        rt.watchdog_fn = watchdog
        with patch.object(replay, "_associate_current_obbs", return_value=associations):
            results = [process_frame(rt, i, self.frame()) for i in range(3)]
        self.assertNotIn(0, results[0].tracked_hands)
        self.assertNotIn(0, rt.previous_poses)
        self.assertNotIn(0, rt.displayable_hands)
        self.assertIn(1, rt.previous_poses)
        self.assertIn(1, rt.displayable_hands)
        self.assertEqual(rt.tracker.reset_calls, [[0]])
        self.assertEqual(rt.coordinator.anomaly_streaks[0], 3)

    def test_seed_quality_is_observed_once_without_double_counting(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()},
                               "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}], {0: seed})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "absent", 1: "absent"}
        observed = []
        rt.coordinator.observe = lambda h, valid, reason: observed.append((h, valid, reason)) or set()
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs",
                   return_value={0: seed.detections}), \
             patch("run_yolo_obb_umetrack_replay.evaluate_watchdog",
                   return_value=type("M", (), {"valid": True, "reason": "ok"})()):
            process_frame(rt, 0, self.frame())
        self.assertEqual(observed, [(0, True, "ok")])

    def test_invalid_seed_quality_observes_once_then_recovers_immediately(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()},
                               "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}], {0: seed})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "absent", 1: "absent"}
        observed = []
        rt.coordinator.observe = lambda h, valid, reason: observed.append((h, valid, reason)) or set()
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs",
                   return_value={0: seed.detections}), \
             patch("run_yolo_obb_umetrack_replay.evaluate_watchdog",
                   return_value=type("M", (), {"valid": False, "reason": "iou_below_threshold"})()):
            result = process_frame(rt, 0, self.frame())
        self.assertEqual(observed, [(0, False, "iou_below_threshold")])
        self.assertNotIn(0, result.tracked_hands)
        self.assertNotIn(0, rt.previous_poses)
        self.assertEqual(rt.tracker.reset_calls, [[0]])

    def test_malformed_second_seed_is_atomic_before_first_seed_mutation(self):
        import run_yolo_obb_umetrack_replay as replay
        seeds = {h: type("S", (), {"crop_cameras": {0: object(), 1: object()},
                                    "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
                 for h in (0, 1)}
        rt = self.runtime([{0: self.pose(), 1: self.pose()}], seeds)
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "absent", 1: "absent"}
        before = (dict(rt.coordinator.states), list(rt.coordinator.observes),
                  set(rt.displayable_hands), dict(rt.previous_poses), list(rt.tracker.reset_calls))
        with patch.object(replay, "_associate_current_obbs",
                          return_value={0: seeds[0].detections, 1: {0: seeds[1].detections[0]}}), \
                          self.assertRaises(ValueError):
            process_frame(rt, 0, self.frame())
        after = (dict(rt.coordinator.states), list(rt.coordinator.observes),
                 set(rt.displayable_hands), dict(rt.previous_poses), list(rt.tracker.reset_calls))
        self.assertEqual(after, before)

    def test_lost_hand_then_malformed_current_association_is_fully_atomic(self):
        """Structural detector errors must not commit the preceding loss."""
        import run_yolo_obb_umetrack_replay as replay

        rt = self.runtime([{1: self.pose()}], {})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.coordinator.anomaly_streaks = {0: 4, 1: 2}
        rt.coordinator.latest_reasons = {0: "old-loss", 1: "ok"}
        rt.coordinator.should_detect = lambda _i, _tracked: True
        rt.displayable_hands = {0, 1}
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.projection_observations = {99: "projection-sentinel"}
        rt.suspect_hands = {0}
        rt.force_detect_hands = {0}
        rt.pose_health_reasons = {0: "old-loss"}
        rt.tracker.reset_calls = []
        before = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                  dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                  dict(rt.previous_poses), dict(rt.projection_observations),
                  set(rt.suspect_hands), dict(rt.pose_health_reasons),
                  list(rt.tracker.reset_calls))
        malformed = {0: type("D", (), {"corners": np.zeros((4, 2))})()}
        with patch.object(replay, "_associate_current_obbs", return_value={1: malformed}), \
                self.assertRaises(ValueError):
            process_frame(rt, 0, self.frame())
        self.assertEqual(rt.force_detect_hands, set())
        after = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                 dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                 dict(rt.previous_poses), dict(rt.projection_observations),
                 set(rt.suspect_hands), dict(rt.pose_health_reasons),
                 list(rt.tracker.reset_calls))
        self.assertEqual(after, before)

    def test_incoherent_watchdog_tuple_is_fully_atomic(self):
        """Malformed watchdog output must not leave coordinator/display residue."""
        import run_yolo_obb_umetrack_replay as replay

        rt = self.runtime([{0: self.pose(), 1: self.pose()}], {})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.coordinator.anomaly_streaks = {0: 3, 1: 1}
        rt.coordinator.latest_reasons = {0: "ok", 1: "old"}
        rt.coordinator.should_detect = lambda _i, _tracked: True
        rt.displayable_hands = {0, 1}
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.projection_observations = {98: "projection-sentinel"}
        rt.suspect_hands = {1}
        rt.force_detect_hands = {1}
        rt.pose_health_reasons = {1: "old"}
        rt.tracker.reset_calls = []
        detection = type("D", (), {"corners": np.zeros((4, 2))})()
        associations = {0: {0: detection, 1: detection}, 1: {0: detection, 1: detection}}
        before = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                  dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                  dict(rt.previous_poses), dict(rt.projection_observations),
                  set(rt.suspect_hands), dict(rt.pose_health_reasons),
                  list(rt.tracker.reset_calls))
        rt.watchdog_fn = lambda _d, _o, _f: (False, "ok")
        with patch.object(replay, "_associate_current_obbs", return_value=associations), \
                self.assertRaises(ValueError):
            process_frame(rt, 0, self.frame())
        self.assertEqual(rt.force_detect_hands, set())
        after = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                 dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                 dict(rt.previous_poses), dict(rt.projection_observations),
                 set(rt.suspect_hands), dict(rt.pose_health_reasons),
                 list(rt.tracker.reset_calls))
        self.assertEqual(after, before)

    def test_incoherent_pose_health_is_fully_atomic(self):
        rt = self.runtime([{0: self.pose(), 1: self.pose()}], {})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.coordinator.anomaly_streaks = {0: 3, 1: 1}
        rt.coordinator.latest_reasons = {0: "old", 1: "ok"}
        rt.coordinator.should_detect = lambda _i, _tracked: False
        rt.displayable_hands = {0, 1}
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.projection_observations = {98: "projection-sentinel"}
        rt.suspect_hands, rt.force_detect_hands = {0}, {0}
        rt.pose_health_reasons = {0: "old"}
        rt.tracker.reset_calls = []
        before = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                  dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                  dict(rt.previous_poses), dict(rt.projection_observations),
                  set(rt.suspect_hands), dict(rt.pose_health_reasons), list(rt.tracker.reset_calls))
        rt.pose_health_fn = lambda *_args: object()
        with self.assertRaises(ValueError):
            process_frame(rt, 0, self.frame())
        after = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                 dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                 dict(rt.previous_poses), dict(rt.projection_observations),
                 set(rt.suspect_hands), dict(rt.pose_health_reasons), list(rt.tracker.reset_calls))
        self.assertEqual(after, before)
        self.assertEqual(rt.force_detect_hands, set())

    def test_lost_hand_and_late_sibling_health_error_is_atomic(self):
        rt = self.runtime([{1: self.pose()}], {})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.coordinator.anomaly_streaks = {0: 2, 1: 1}
        rt.coordinator.latest_reasons = {0: "old", 1: "ok"}
        rt.displayable_hands = {0, 1}
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.projection_observations = {99: "projection-sentinel"}
        rt.suspect_hands, rt.force_detect_hands = {1}, {1}
        rt.pose_health_reasons = {1: "old"}
        rt.tracker.reset_calls = []
        before = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                  dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                  dict(rt.previous_poses), dict(rt.projection_observations),
                  set(rt.suspect_hands), dict(rt.pose_health_reasons), list(rt.tracker.reset_calls))
        rt.pose_health_fn = lambda hand, *_args: (_ for _ in ()).throw(ValueError("late health error")) if hand == 1 else None
        with self.assertRaises(ValueError):
            process_frame(rt, 0, self.frame())
        after = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                 dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                 dict(rt.previous_poses), dict(rt.projection_observations),
                 set(rt.suspect_hands), dict(rt.pose_health_reasons), list(rt.tracker.reset_calls))
        self.assertEqual(after, before)
        self.assertEqual(rt.force_detect_hands, set())

    def test_nonfinite_projection_is_fully_atomic(self):
        class BadCam(self.Cam):
            def world_to_eye(self, points):
                values = super().world_to_eye(points)
                values[0, 0] = np.nan
                return values
        class BadCal:
            cameras = [BadCam(), BadCam()]
        rt = self.runtime([{0: self.pose()}], {})
        rt.calibration = BadCal()
        rt.coordinator.states = {0: "tracking", 1: "absent"}
        rt.coordinator.anomaly_streaks = {0: 1, 1: 0}
        rt.coordinator.latest_reasons = {0: "old", 1: ""}
        rt.displayable_hands = {0}
        rt.previous_poses = {0: self.pose()}
        rt.projection_observations = {99: "projection-sentinel"}
        rt.suspect_hands, rt.force_detect_hands = {0}, {0}
        rt.pose_health_reasons = {0: "old"}
        rt.tracker.reset_calls = []
        before = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                  dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                  dict(rt.previous_poses), dict(rt.projection_observations),
                  set(rt.suspect_hands), dict(rt.pose_health_reasons), list(rt.tracker.reset_calls))
        with self.assertRaises(ValueError):
            process_frame(rt, 0, self.frame())
        after = (dict(rt.coordinator.states), dict(rt.coordinator.anomaly_streaks),
                 dict(rt.coordinator.latest_reasons), set(rt.displayable_hands),
                 dict(rt.previous_poses), dict(rt.projection_observations),
                 set(rt.suspect_hands), dict(rt.pose_health_reasons), list(rt.tracker.reset_calls))
        self.assertEqual(after, before)
        self.assertEqual(rt.force_detect_hands, set())

    def test_invalid_seed_quality_is_recoverable_and_schedules_next_detection(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}, {}], {0: seed})
        rt.coordinator.states[0] = "absent"
        rt.coordinator.should_detect = lambda i, tracked: True
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value={0: {0: seed.detections[0], 1: seed.detections[1]}}), patch("run_yolo_obb_umetrack_replay.evaluate_watchdog", return_value=type("M", (), {"valid": False, "reason": "iou_below_threshold"})()):
            result = process_frame(rt, 0, self.frame())
        self.assertNotIn(0, result.tracked_hands)
        self.assertNotIn(0, result.seeds)
        self.assertNotIn(0, rt.previous_poses)
        self.assertEqual(rt.tracker.reset_calls, [[0]])
        self.assertEqual(rt.coordinator.states[0], "recovering")
        self.assertEqual(result.diagnostics["hands"]["0"]["decision"], {"valid": False, "reason": "iou_below_threshold"})
        self.assertTrue(rt.coordinator.should_detect(1, []))

    def test_invalid_seed_quality_keeps_valid_seed_and_recovers_only_bad_hand(self):
        seeds = {0: type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})(), 1: type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.ones((4, 2)), 1: np.ones((4, 2))}})()}
        rt = self.runtime([{0: self.pose(), 1: self.pose()}], seeds)
        rt.coordinator.states = {0: "absent", 1: "absent"}
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value={0: seeds[0].detections, 1: seeds[1].detections}), patch("run_yolo_obb_umetrack_replay.evaluate_watchdog", side_effect=[type("M", (), {"valid": False, "reason": "iou_below_threshold"})(), type("M", (), {"valid": True, "reason": "ok"})()]):
            result = process_frame(rt, 0, self.frame())
        self.assertNotIn(0, result.tracked_hands)
        self.assertIn(1, result.tracked_hands)
        self.assertNotIn(0, result.seeds)
        self.assertIn(1, result.seeds)
        self.assertEqual(rt.tracker.reset_calls, [[0]])
        self.assertEqual(rt.coordinator.states[0], "recovering")
        self.assertEqual(rt.coordinator.states[1], "tracking")

    def test_bootstrap_failures_are_exposed_as_json_native_diagnostics(self):
        import json
        class Bootstrap:
            last_failures = {(3, 4): "invalid crop geometry"}
            def seed(self, frame, detections, previous): return {}
        rt = self.runtime([{0: self.pose()}], {})
        rt.bootstrap = Bootstrap()
        rt.calibration = self.Cal()
        result = process_frame(rt, 0, self.frame())
        self.assertEqual(result.diagnostics["bootstrap_failures"]["(3, 4)"], "invalid crop geometry")
        payload = json.loads(json.dumps(result.to_jsonable()))
        self.assertIn("bootstrap_failures", payload["diagnostics"])

    def test_lost_hand_becomes_seedable_without_resetting_other_hand(self):
        from lib.realtime.yolo_state import YoloTrackingCoordinator, HandLifecycle
        outputs = [{0: self.pose(), 1: self.pose()}, {0: self.pose()}]
        rt = self.runtime(outputs, {})
        rt.coordinator = YoloTrackingCoordinator(search_interval=1, verify_interval=1, max_anomalies=3)
        rt.calibration = object()
        process_frame(rt, 0, self.frame())
        process_frame(rt, 1, self.frame())
        self.assertEqual(rt.coordinator.get_state(0), HandLifecycle.ABSENT)
        self.assertEqual(rt.coordinator.get_state(1), HandLifecycle.ABSENT)
        self.assertIn(1, rt.coordinator.seedable_hands())
        self.assertIn(0, rt.coordinator.seedable_hands())

    def test_empty_association_does_not_accept_unverified_seed(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()},
                               "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}], {0: seed})
        rt.calibration = self.Cal()
        rt.coordinator.states[0] = "absent"
        rt.watchdog_fn = lambda _d, _o, _f: (True, "ok")
        with self.assertRaisesRegex(ValueError, "stereo OBB"):
            process_frame(rt, 0, self.frame())

    def test_suspect_tracking_state_accepts_early_stereo_seed(self):
        """A suspect hand may be reseeded while lifecycle state is tracking."""
        seed = type("S", (), {
            "crop_cameras": {0: object(), 1: object()},
            "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))},
        })()
        rt = self.runtime([{0: self.pose(), 1: self.pose()}], {0: seed})
        rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.suspect_hands = {0}
        rt.force_detect_hands = {0}
        rt.pose_health_reasons = {0: "wrist_jump_above_threshold"}
        rt.displayable_hands = {1}
        rt.coordinator.should_detect = lambda _i, _tracked: True
        associations = {0: seed.detections, 1: seed.detections}
        observed = []
        rt.coordinator.observe = lambda h, valid, reason: observed.append((h, valid, reason)) or set()
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value=associations), \
                patch("run_yolo_obb_umetrack_replay.evaluate_watchdog", return_value=type("M", (), {"valid": True, "reason": "ok"})()):
            result = process_frame(rt, 0, self.frame())
        self.assertIn(0, result.tracked_hands)
        self.assertEqual(rt.tracker.reset_calls, [[0]])
        self.assertIn((0, True, "ok"), observed)
        self.assertEqual(sum(hand == 0 for hand, _valid, _reason in observed), 1)
        self.assertEqual(rt.early_seed_status, {0: "accepted"})
        self.assertNotIn(0, rt.pose_health_reasons)
        self.assertEqual(result.to_jsonable()["diagnostics"]["early_seed_status"], {"0": "accepted"})
        accepted = result.to_jsonable()["diagnostics"]["hands"]["0"]
        self.assertEqual(result.to_jsonable()["diagnostics"]["forced_detection_hands"], [0])
        self.assertEqual((accepted["pose_health_reason"], accepted["lifecycle"], accepted["anomaly_streak"], accepted["suspect"]),
                         ("ok", "tracking", 0, True))

    def test_bootstrap_previous_excludes_only_suspect_and_keeps_sibling(self):
        seed = type("S", (), {
            "crop_cameras": {0: object(), 1: object()},
            "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))},
        })()
        rt = self.runtime([{0: self.pose(), 1: self.pose()}, {0: self.pose(), 1: self.pose()}], {})
        rt.coordinator.should_detect = lambda _i, _tracked: True
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.displayable_hands = {0, 1}
        rt.suspect_hands = {0}
        seen = []
        rt.bootstrap.seed = lambda _f, _d, previous: seen.append(dict(previous)) or {}
        process_frame(rt, 0, self.frame())
        self.assertEqual(set(seen[0]), {1})
        rt.suspect_hands = {1}
        process_frame(rt, 1, self.frame())
        self.assertEqual(set(seen[1]), {0})

    def test_unavailable_suspect_seed_stays_hidden_then_reaches_three_strikes(self):
        from lib.realtime.yolo_state import YoloTrackingCoordinator, HandLifecycle
        outputs = [{0: self.pose(), 1: self.pose()} for _ in range(4)]
        rt = self.runtime(outputs, {})
        rt.calibration = self.Cal()
        rt.coordinator = YoloTrackingCoordinator(search_interval=1, verify_interval=1, max_anomalies=3)
        rt.coordinator.states = {0: HandLifecycle.TRACKING, 1: HandLifecycle.TRACKING}
        rt.previous_poses = {0: self.pose(), 1: self.pose()}
        rt.displayable_hands = {1}
        rt.suspect_hands = {0}
        rt.force_detect_hands = {0}
        corners = np.array([[190, 190], [210, 190], [210, 210], [190, 210]], float)
        associations = {1: {0: corners, 1: corners}}
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value=associations):
            results = [process_frame(rt, 0, self.frame())]
            self.assertIn(0, rt.previous_poses)  # grace pose before strike three
            results.extend(process_frame(rt, i, self.frame()) for i in range(1, 4))
        self.assertEqual(results[0].diagnostics["early_seed_status"], {"0": "unavailable"})
        unavailable = results[0].to_jsonable()["diagnostics"]["hands"]["0"]
        self.assertFalse(unavailable["tracked"])
        self.assertIsNone(unavailable["landmarks"])
        self.assertIsNone(unavailable["raw"])
        self.assertNotIn("0", results[0].to_jsonable()["associated_obbs"])
        self.assertNotIn(0, results[0].tracked_hands)
        self.assertEqual(rt.tracker.reset_calls, [[0]])
        self.assertNotIn(0, rt.previous_poses)
        self.assertIn(1, rt.previous_poses)
        self.assertIn(1, rt.displayable_hands)
        self.assertEqual(rt.coordinator.get_state(0), HandLifecycle.RECOVERING)

    def test_malformed_early_seed_rejects_before_history_reset(self):
        seed = type("S", (), {"crop_cameras": {0: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}], {0: seed})
        rt.calibration = self.Cal()
        rt.suspect_hands = {0}
        rt.force_detect_hands = {0}
        with self.assertRaisesRegex(ValueError, "both views"):
            process_frame(rt, 0, self.frame())
        self.assertEqual(rt.tracker.reset_calls, [])
        self.assertEqual(rt.suspect_hands, {0})
        self.assertEqual(rt.force_detect_hands, set())  # scheduler token consumed

    def test_early_seed_missing_tracker_pose_allows_only_one_reset(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{}], {0: seed})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.suspect_hands = {0}
        rt.force_detect_hands = {0}
        associations = {0: seed.detections}
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value=associations), self.assertRaisesRegex(ValueError, "missing projection"):
            process_frame(rt, 0, self.frame())
        self.assertEqual(rt.tracker.reset_calls, [[0]])
        self.assertEqual(rt.suspect_hands, {0})

    def test_early_seed_cannot_steal_sibling_obb_owner(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        sibling = {0: np.ones((4, 2)), 1: np.ones((4, 2))}
        rt = self.runtime([{0: self.pose(), 1: self.pose()}], {0: seed})
        rt.calibration = self.Cal()
        rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.suspect_hands = {0}
        rt.displayable_hands = {1}
        observed = []
        rt.coordinator.observe = lambda h, valid, reason: observed.append((h, valid, reason)) or set()
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value={0: sibling, 1: sibling}):
            result = process_frame(rt, 0, self.frame())
        self.assertNotIn(0, result.tracked_hands)
        self.assertIn(1, result.tracked_hands)
        sibling = result.to_jsonable()["diagnostics"]["hands"]["1"]
        self.assertTrue(sibling["tracked"])
        self.assertEqual(sibling["lifecycle"], "tracking")
        self.assertIsNotNone(sibling["landmarks"])
        self.assertIn((0, False, "identity_mismatch"), observed)
        self.assertEqual(rt.tracker.reset_calls, [[0]])

    def test_rejected_early_hand_stays_purged_on_tracking_only_stale_output(self):
        from lib.realtime.yolo_state import YoloTrackingCoordinator, HandLifecycle
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        outputs = [{0: self.pose(), 1: self.pose()}, {0: self.pose(), 1: self.pose()}]
        rt = self.runtime(outputs, {0: seed})
        rt.calibration = self.Cal()
        rt.coordinator = YoloTrackingCoordinator(1, 1, 3)
        rt.coordinator.states = {0: HandLifecycle.TRACKING, 1: HandLifecycle.TRACKING}
        rt.suspect_hands = {0}
        rt.displayable_hands = {1}
        rt.coordinator.should_detect = lambda i, _tracked: i == 0
        associations = {0: seed.detections, 1: seed.detections}
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value=associations), \
                patch("run_yolo_obb_umetrack_replay.evaluate_watchdog", return_value=type("M", (), {"valid": False, "reason": "iou_below_threshold"})()):
            rejected = process_frame(rt, 0, self.frame())
        rejected_hand = rejected.to_jsonable()["diagnostics"]["hands"]["0"]
        self.assertFalse(rejected_hand["tracked"])
        self.assertIsNone(rejected_hand["landmarks"])
        self.assertIsNone(rejected_hand["raw"])
        self.assertTrue(rejected_hand["suspect"])
        self.assertEqual(rt.coordinator.get_state(0), HandLifecycle.RECOVERING)
        stale = process_frame(rt, 1, self.frame())
        self.assertEqual(stale.diagnostics["early_seed_status"], {})
        self.assertNotIn(0, stale.tracked_hands)
        self.assertNotIn(0, rt.previous_poses)
        self.assertNotIn(0, rt.projection_observations)
        self.assertNotIn(0, rt.displayable_hands)
        self.assertIn(1, rt.previous_poses)
        self.assertEqual(rt.tracker.reset_calls, [[0]])

    def test_process_rejects_fractional_tracker_hand_id(self):
        for key in (0.5, 1.0, "0", True, 2):
            with self.subTest(key=key):
                rt = self.runtime([{key: self.pose()}], {})
                with self.assertRaisesRegex(ValueError, "hand index"):
                    process_frame(rt, 0, self.frame())

    def test_process_rejects_nonexact_bootstrap_and_association_hand_ids(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}], {0.5: seed})
        with self.assertRaisesRegex(ValueError, "bootstrap hand index"):
            process_frame(rt, 0, self.frame())

    def test_early_attempt_exception_reports_current_status_not_stale_runtime_status(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}], {0: seed})
        rt.calibration = self.Cal(); rt.coordinator.states = {0: "tracking", 1: "tracking"}
        rt.suspect_hands = {0}; rt.force_detect_hands = {0}; rt.early_seed_status = {1: "old"}
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value={0: seed.detections}), \
                patch.object(rt, "pose_validator", side_effect=ValueError("boom")), \
                self.assertRaises(ValueError):
            process_frame(rt, 0, self.frame())
        diagnostics = rt.frame_results[-1].diagnostics
        self.assertEqual(diagnostics["early_seed_status"], {"0": "attempted"})
        self.assertEqual(set(diagnostics["hands"]), {"0", "1"})
        self.assertEqual(diagnostics["hands"]["0"]["pose_health_reason"], "not_evaluated")
        json.dumps(rt.frame_results[-1].to_jsonable(), allow_nan=False)
        self.assertEqual(rt.early_seed_status, {1: "old"})

    def test_process_rejects_nonexact_seed_and_association_view_ids(self):
        detections = {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}
        for crops, message in (({True: object(), 1: object()}, "seed crop"),
                               ({0.0: object(), 1: object()}, "seed crop"),
                               ({0: object(), "1": object()}, "seed crop")):
            seed = type("S", (), {"crop_cameras": crops, "detections": detections})()
            rt = self.runtime([{0: self.pose()}], {0: seed}); rt.suspect_hands = {0}
            with self.subTest(crops=crops), self.assertRaisesRegex(ValueError, "view index"):
                process_frame(rt, 0, self.frame())
            self.assertEqual(rt.tracker.reset_calls, [])
        rt = self.runtime([{0: self.pose()}], {})
        bad_association = {0: {True: np.zeros((4, 2)), 1: np.zeros((4, 2))}}
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value=bad_association), self.assertRaisesRegex(ValueError, "view index"):
            process_frame(rt, 0, self.frame())
        rt = self.runtime([{0: self.pose()}], {})
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value={"0": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}}), self.assertRaisesRegex(ValueError, "current OBB hand index"):
            process_frame(rt, 0, self.frame())

    def test_process_rejects_boolean_or_fractional_force_and_suspect_ids(self):
        rt = self.runtime([{0: self.pose()}], {})
        rt.force_detect_hands = {True}
        with self.assertRaisesRegex(ValueError, "force_detect_hands"):
            process_frame(rt, 0, self.frame())
        rt = self.runtime([{0: self.pose()}], {})
        rt.suspect_hands = {"0"}
        with self.assertRaisesRegex(ValueError, "suspect_hands"):
            process_frame(rt, 0, self.frame())

    def test_nonfinite_early_seed_detection_is_rejected_before_reset(self):
        bad = np.full((4, 2), np.nan)
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: bad, 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}], {0: seed})
        rt.calibration = self.Cal(); rt.suspect_hands = {0}; rt.force_detect_hands = {0}
        with self.assertRaisesRegex(ValueError, "finite"):
            process_frame(rt, 0, self.frame())
        self.assertEqual(rt.tracker.reset_calls, [])
        self.assertEqual(rt.suspect_hands, {0})

    def test_malformed_current_association_value_allows_only_early_reset(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        rt = self.runtime([{0: self.pose()}], {0: seed})
        rt.calibration = self.Cal(); rt.coordinator.states = {0: "tracking", 1: "tracking"}; rt.suspect_hands = {0}; rt.force_detect_hands = {0}
        malformed = {0: np.zeros((3, 2)), 1: np.zeros((4, 2))}
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value={0: malformed}), self.assertRaisesRegex(ValueError, "corners"):
            process_frame(rt, 0, self.frame())
        self.assertEqual(rt.tracker.reset_calls, [])  # association is pre-track validated
        self.assertEqual(rt.suspect_hands, {0})

    def test_early_seed_projection_depth_error_allows_only_pretrack_reset(self):
        seed = type("S", (), {"crop_cameras": {0: object(), 1: object()}, "detections": {0: np.zeros((4, 2)), 1: np.zeros((4, 2))}})()
        class FarCam(self.Cam):
            def world_to_eye(self, points): return np.asarray(points, dtype=float) + np.array([0, 0, 2000.0])
        class FarCal:
            cameras = [self.Cam(), FarCam()]
        rt = self.runtime([{0: self.pose()}], {0: seed})
        rt.calibration = FarCal(); rt.coordinator.states = {0: "tracking", 1: "tracking"}; rt.suspect_hands = {0}
        associations = {0: seed.detections}
        before = (dict(rt.coordinator.states), set(rt.displayable_hands), dict(rt.previous_poses), set(rt.suspect_hands), dict(rt.pose_health_reasons))
        with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value=associations), self.assertRaisesRegex(ValueError, "depth consistency"):
            process_frame(rt, 0, self.frame())
        self.assertEqual(rt.tracker.reset_calls, [[0]])
        self.assertEqual((dict(rt.coordinator.states), set(rt.displayable_hands), dict(rt.previous_poses), set(rt.suspect_hands), dict(rt.pose_health_reasons)), before)

    def test_main_writer_uses_actual_stereo_dimensions(self):
        import run_yolo_obb_umetrack_replay as replay
        class Capture:
            instances = []
            def __init__(self, *a): self._fps = 30.; self.closed = False; Capture.instances.append(self)
            def frames(self):
                im = np.zeros((600, 700), np.uint8)
                return iter([type("F", (), {"left": im, "right": im})()])
            def close(self): self.closed = True
        class Writer:
            instances = []
            def __init__(self, *a): self.args = a; self.released = False; Writer.instances.append(self)
            def isOpened(self): return True
            def write(self, image): self.image_shape = image.shape
            def release(self): self.released = True
        result = type("R", (), {"detections": [], "detection_ran": False, "to_jsonable": lambda s: {"ok": 1}})()
        class Records:
            def write(self, value): pass
            def close(self): pass
        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td) / n for n in ("left", "right", "cal", "model")]
            for p in paths: p.touch()
            fake_rt = types.ModuleType("run_realtime_stereo"); fake_rt.input_frame_from_stereo = lambda f, c: f; fake_rt.load_generic_hand_model = lambda root: object()
            fake_tracker = types.ModuleType("lib.tracker.tracker"); fake_tracker.HandTracker = type("HT", (), {"_input_size": (256, 256), "__init__": lambda s,*a: None}); fake_tracker.HandTrackerOpts = type("HO", (), {})
            fake_loader = types.ModuleType("lib.models.model_loader"); fake_loader.load_pretrained_model = lambda p: object()
            fake_overlay = types.ModuleType("lib.realtime.overlay"); fake_overlay.render_yolo_detections = lambda imgs, d, detection_frame=False: imgs
            import lib.tracker as tracker_package
            tracker_package.tracker = fake_tracker
            with patch.dict(sys.modules, {"run_realtime_stereo": fake_rt, "lib.tracker.tracker": fake_tracker, "lib.models.model_loader": fake_loader, "lib.realtime.overlay": fake_overlay}), patch.object(replay, "StereoVideoCapture", Capture), patch.object(replay.cv2, "VideoWriter", Writer), patch.object(replay, "process_frame", return_value=result), patch("pathlib.Path.open", return_value=Records()), patch("lib.realtime.calibration.load_stereo_calibration", return_value=type("C", (), {"camera_angles": [0., 0.]})()), patch.object(replay, "YoloObbDetector", return_value=object()), patch.object(replay, "YoloStereoBootstrap", return_value=object()), patch("lib.tracker.tracker.HandTracker"):
                replay.main(["--left-video", str(paths[0]), "--right-video", str(paths[1]), "--calibration", str(paths[2]), "--model", str(paths[3]), "--output", str(Path(td)/"out.mp4"), "--json-output", str(Path(td)/"out.jsonl")])
        self.assertEqual(Writer.instances[-1].args[-1], (1400, 600))

    def test_main_writer_preserves_rendered_bgr_frames(self):
        import run_yolo_obb_umetrack_replay as replay

        class Capture:
            def __init__(self, *args):
                self._fps = 30.0

            def frames(self):
                image = np.zeros((12, 16), np.uint8)
                yield type("F", (), {"left": image, "right": image})()

            def close(self):
                pass

        class Writer:
            image = None

            def __init__(self, *args):
                self.released = False

            def isOpened(self):
                return True

            def write(self, image):
                Writer.image = image

            def release(self):
                self.released = True

        result = type("R", (), {"detections": [[object()], []], "detection_ran": True,
                                "to_jsonable": lambda self: {"ok": 1}})()

        class Records:
            def write(self, value):
                pass

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td) / name for name in ("left", "right", "cal", "model")]
            for path in paths:
                path.touch()
            output, json_output = Path(td) / "out.mp4", Path(td) / "out.jsonl"
            fake_rt = types.ModuleType("run_realtime_stereo")
            fake_rt.input_frame_from_stereo = lambda frame, calibration: frame
            fake_rt.load_generic_hand_model = lambda root: object()
            fake_tracker = types.ModuleType("lib.tracker.tracker")
            fake_tracker.HandTracker = type("HT", (), {"_input_size": (8, 8), "__init__": lambda self, *args: None})
            fake_tracker.HandTrackerOpts = type("HO", (), {})
            fake_loader = types.ModuleType("lib.models.model_loader")
            fake_loader.load_pretrained_model = lambda path: object()
            fake_overlay = types.ModuleType("lib.realtime.overlay")
            fake_overlay.render_yolo_detections = lambda images, detections, detection_frame=False: [
                np.repeat(image[..., None], 3, axis=2) for image in images
            ]
            import lib.tracker as tracker_package
            tracker_package.tracker = fake_tracker
            with patch.dict(sys.modules, {"run_realtime_stereo": fake_rt,
                                           "lib.tracker.tracker": fake_tracker,
                                           "lib.models.model_loader": fake_loader,
                                           "lib.realtime.overlay": fake_overlay}), \
                 patch.object(replay, "StereoVideoCapture", Capture), \
                 patch.object(replay.cv2, "VideoWriter", Writer), \
                 patch.object(replay, "process_frame", return_value=result), \
                 patch("pathlib.Path.open", return_value=Records()), \
                 patch("lib.realtime.calibration.load_stereo_calibration",
                       return_value=type("C", (), {"camera_angles": [0.0, 0.0]})()), \
                 patch.object(replay, "YoloObbDetector", return_value=object()), \
                 patch.object(replay, "YoloStereoBootstrap", return_value=object()), \
                 patch("lib.tracker.tracker.HandTracker"):
                replay.main(["--left-video", str(paths[0]), "--right-video", str(paths[1]),
                             "--calibration", str(paths[2]), "--model", str(paths[3]),
                             "--output", str(output), "--json-output", str(json_output)])

        self.assertEqual(Writer.image.shape, (12, 32, 3))

    def test_writer_frame_normalization_rejects_malformed_channels(self):
        import run_yolo_obb_umetrack_replay as replay

        with self.assertRaisesRegex(ValueError, "grayscale or BGR"):
            replay._normalize_writer_frame(np.zeros((4, 4, 4), np.uint8))


if __name__ == "__main__":
    unittest.main()
