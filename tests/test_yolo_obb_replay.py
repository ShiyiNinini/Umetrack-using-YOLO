import unittest
from unittest.mock import patch

import cv2
import numpy as np

from lib.realtime.capture import StereoVideoCapture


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

    def test_reports_exact_frame_when_one_side_ends_early(self):
        image = np.zeros((800, 848), dtype=np.uint8)
        left = FakeVideoCapture([image, image])
        right = FakeVideoCapture([image])

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            capture = StereoVideoCapture("left.mp4", "right.mp4", strict_frame_count=False)
            frames = capture.frames()
            next(frames)
            with self.assertRaisesRegex(RuntimeError, r"frame 1"):
                next(frames)

    def test_normal_simultaneous_eof_does_not_error(self):
        image = np.zeros((800, 848), dtype=np.uint8)
        left = FakeVideoCapture([image])
        right = FakeVideoCapture([image])

        with patch("lib.realtime.capture.cv2.VideoCapture", side_effect=[left, right]):
            capture = StereoVideoCapture("left.mp4", "right.mp4")
            self.assertEqual(len(list(capture.frames())), 1)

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
