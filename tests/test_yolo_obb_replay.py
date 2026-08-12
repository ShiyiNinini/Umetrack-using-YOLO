from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from lib.realtime.capture import StereoVideoCapture
from run_yolo_obb_umetrack_replay import ReplayRuntime, build_parser, process_frame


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
    class Coordinator:
        def __init__(self): self.calls = []; self.states = {0: "absent", 1: "absent"}
        def should_detect(self, index, tracked): self.calls.append((index, tracked)); return index == 0
        def seedable_hands(self): return {0, 1}
        def accept_seed(self, hand): self.states[hand] = "tracking"
        def mark_tracked(self, hand): self.states[hand] = "tracking"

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
        self.assertEqual(args.model, "/Users/nishiyi/Documents/FYP/best.pt")
        self.assertEqual((args.min_num_crops, args.search_interval, args.verify_interval, args.anomalies, args.margin), (2, 10, 30, 3, 1.4))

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


if __name__ == "__main__":
    unittest.main()
