import unittest
from queue import Queue

import numpy as np

from lib.realtime.calibration import (
    FactoryExtrinsics,
    FactoryIntrinsics,
    KannalaBrandt4CameraModel,
    calibration_from_factory,
    calibration_from_realsense_profiles,
    format_calibration_summary,
)
from lib.realtime.bootstrap import HandDetection, MediaPipeStereoBootstrapDetector
from lib.realtime.capture import replace_latest
from lib.realtime.geometry import coarse_wrist_pose, triangulate_landmarks
from lib.realtime.overlay import HAND_CONNECTIONS, draw_landmarks, project_landmarks
from lib.realtime.state import TrackingMode, TrackingStateMachine


class CalibrationTests(unittest.TestCase):
    def make_intrinsics(self):
        return FactoryIntrinsics(
            width=848,
            height=800,
            fx=285.0,
            fy=286.0,
            cx=424.0,
            cy=400.0,
            coeffs=(0.01, -0.001, 0.0001, -0.00001),
            model="kannala_brandt4",
        )

    def test_kannala_brandt_round_trip(self):
        intrinsics = self.make_intrinsics()
        camera = KannalaBrandt4CameraModel.from_factory(intrinsics)
        eye_points = np.array(
            [[0.0, 0.0, 1.0], [0.2, -0.1, 1.0], [-0.5, 0.3, 1.2]],
            dtype=np.float64,
        )

        pixels = camera.eye_to_window(eye_points)
        recovered_rays = camera.window_to_eye(pixels)
        expected_rays = eye_points / np.linalg.norm(eye_points, axis=1, keepdims=True)

        np.testing.assert_allclose(recovered_rays, expected_rays, atol=1e-7)

    def test_factory_extrinsics_become_right_camera_to_world_in_millimetres(self):
        intrinsics = self.make_intrinsics()
        left_to_right = FactoryExtrinsics(
            rotation=np.eye(3),
            translation_m=np.array([-0.064, 0.0, 0.0]),
        )

        calibration = calibration_from_factory(
            intrinsics,
            intrinsics,
            left_to_right,
            device_name="Intel RealSense T265",
            serial="test-serial",
        )

        np.testing.assert_allclose(
            calibration.cameras[0].camera_to_world_xf,
            np.eye(4),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            calibration.cameras[1].camera_to_world_xf[:3, 3],
            np.array([64.0, 0.0, 0.0]),
            atol=1e-6,
        )
        self.assertAlmostEqual(calibration.baseline_mm, 64.0)

    def test_calibration_summary_includes_intrinsics_distortion_and_extrinsics(self):
        intrinsics = self.make_intrinsics()
        calibration = calibration_from_factory(
            intrinsics,
            intrinsics,
            FactoryExtrinsics(np.eye(3), np.array([-0.064, 0.0, 0.0])),
            device_name="Intel RealSense T265",
            serial="abc123",
        )

        summary = format_calibration_summary(calibration)

        self.assertIn("Intel RealSense T265", summary)
        self.assertIn("baseline=64.00mm", summary)
        self.assertIn("left: 848x800", summary)
        self.assertIn("f=(285.000000,286.000000)", summary)
        self.assertIn("coeffs=(0.01,-0.001,0.0001,-1e-05)", summary)
        self.assertIn("camera_to_world=", summary)

    def test_factory_calibration_rejects_wrong_distortion_model(self):
        intrinsics = self.make_intrinsics()
        invalid = FactoryIntrinsics(**{**intrinsics.__dict__, "model": "brown_conrady"})

        with self.assertRaisesRegex(ValueError, "KANNALA_BRANDT4"):
            calibration_from_factory(
                invalid,
                intrinsics,
                FactoryExtrinsics(np.eye(3), np.zeros(3)),
            )

    def test_reads_factory_calibration_from_realsense_profiles(self):
        class FakeIntrinsics:
            width = 848
            height = 800
            fx = 285.0
            fy = 286.0
            ppx = 424.0
            ppy = 400.0
            coeffs = [0.01, -0.001, 0.0001, -0.00001, 0.0]
            model = "distortion.kannala_brandt4"

        class FakeExtrinsics:
            rotation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            translation = [-0.064, 0.0, 0.0]

        class FakeProfile:
            def as_video_stream_profile(self):
                return self

            def get_intrinsics(self):
                return FakeIntrinsics()

            def get_extrinsics_to(self, other):
                return FakeExtrinsics()

        calibration = calibration_from_realsense_profiles(
            FakeProfile(), FakeProfile(), "Intel RealSense T265", "abc123"
        )

        self.assertEqual(calibration.device_name, "Intel RealSense T265")
        self.assertEqual(calibration.serial, "abc123")
        self.assertAlmostEqual(calibration.baseline_mm, 64.0)


class GeometryTests(unittest.TestCase):
    def make_stereo(self):
        intrinsics = FactoryIntrinsics(
            width=640,
            height=480,
            fx=320.0,
            fy=320.0,
            cx=320.0,
            cy=240.0,
            coeffs=(0.0, 0.0, 0.0, 0.0),
            model="kannala_brandt4",
        )
        return calibration_from_factory(
            intrinsics,
            intrinsics,
            FactoryExtrinsics(np.eye(3), np.array([-0.064, 0.0, 0.0])),
        )

    def test_triangulates_synthetic_landmarks(self):
        calibration = self.make_stereo()
        world = np.array(
            [[0.0, 0.0, 450.0], [25.0, -15.0, 500.0], [-30.0, 20.0, 600.0]],
            dtype=np.float64,
        )
        left_pixels = calibration.cameras[0].eye_to_window(
            calibration.cameras[0].world_to_eye(world)
        )
        right_pixels = calibration.cameras[1].eye_to_window(
            calibration.cameras[1].world_to_eye(world)
        )

        result = triangulate_landmarks(
            calibration.cameras,
            left_pixels,
            right_pixels,
            min_depth_mm=100.0,
            max_depth_mm=1000.0,
            max_reprojection_error_px=0.1,
        )

        self.assertEqual(result.valid_count, 3)
        self.assertLess(result.median_reprojection_error_px, 1e-5)
        np.testing.assert_allclose(result.points_world, world, atol=1e-4)

    def test_coarse_wrist_pose_uses_wrist_and_palm_orientation(self):
        landmarks = np.zeros((21, 3), dtype=np.float64)
        landmarks[0] = [10.0, 20.0, 400.0]
        landmarks[5] = [35.0, 45.0, 400.0]
        landmarks[9] = [10.0, 55.0, 400.0]
        landmarks[17] = [-20.0, 43.0, 400.0]

        wrist_xform = coarse_wrist_pose(landmarks)

        np.testing.assert_allclose(wrist_xform[:3, 3], landmarks[0])
        np.testing.assert_allclose(wrist_xform[:3, :3].T @ wrist_xform[:3, :3], np.eye(3), atol=1e-7)
        self.assertAlmostEqual(np.linalg.det(wrist_xform[:3, :3]), 1.0, places=7)
        along_fingers = landmarks[9] - landmarks[0]
        along_fingers /= np.linalg.norm(along_fingers)
        across_palm = landmarks[5] - landmarks[17]
        across_palm /= np.linalg.norm(across_palm)
        self.assertGreater(float(wrist_xform[:3, 0] @ along_fingers), 0.99)
        self.assertGreater(float(wrist_xform[:3, 2] @ across_palm), 0.99)

    def test_right_hand_pose_uses_umetrack_pre_mirror_convention(self):
        landmarks = np.zeros((21, 3), dtype=np.float64)
        landmarks[0] = [0.0, 0.0, 450.0]
        landmarks[5] = [25.0, 30.0, 450.0]
        landmarks[9] = [0.0, 45.0, 450.0]
        landmarks[17] = [-25.0, 30.0, 450.0]

        wrist_xform = coarse_wrist_pose(landmarks, hand_index=1)
        wrist_xform[:3, 0] *= -1.0  # Mirror applied by landmarks_from_hand_pose.
        along_fingers = landmarks[9] - landmarks[0]
        along_fingers /= np.linalg.norm(along_fingers)

        self.assertGreater(float(wrist_xform[:3, 0] @ along_fingers), 0.99)


class BootstrapTests(unittest.TestCase):
    class SequenceDetector:
        def __init__(self, detections):
            self.detections = list(detections)

        def detect(self, image):
            return self.detections.pop(0)

    def make_input_frame_and_pixels(self):
        from lib.tracker.tracker import InputFrame, ViewData

        intrinsics = FactoryIntrinsics(
            width=640,
            height=480,
            fx=320.0,
            fy=320.0,
            cx=320.0,
            cy=240.0,
            coeffs=(0.0, 0.0, 0.0, 0.0),
            model="kannala_brandt4",
        )
        calibration = calibration_from_factory(
            intrinsics,
            intrinsics,
            FactoryExtrinsics(np.eye(3), np.array([-0.064, 0.0, 0.0])),
        )
        world = np.zeros((21, 3), dtype=np.float64)
        for index in range(21):
            world[index] = [((index % 5) - 2) * 12.0, (index // 5) * 14.0, 450.0]
        world[0] = [0.0, 0.0, 450.0]
        world[5] = [25.0, 30.0, 450.0]
        world[9] = [0.0, 45.0, 450.0]
        world[17] = [-25.0, 30.0, 450.0]
        left_pixels = calibration.cameras[0].eye_to_window(
            calibration.cameras[0].world_to_eye(world)
        )
        right_pixels = calibration.cameras[1].eye_to_window(
            calibration.cameras[1].world_to_eye(world)
        )
        frame = InputFrame(
            views=[
                ViewData(np.zeros((480, 640), dtype=np.uint8), calibration.cameras[0], 0.0),
                ViewData(np.zeros((480, 640), dtype=np.uint8), calibration.cameras[1], 0.0),
            ]
        )
        return frame, left_pixels, right_pixels

    def test_mediapipe_bootstrap_returns_single_hand_pose(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        detector = self.SequenceDetector(
            [
                HandDetection(left_pixels, "Left", 0.9),
                HandDetection(right_pixels, "Left", 0.8),
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand="auto",
            min_valid_landmarks=8,
            max_reprojection_error_px=0.1,
        )

        poses = bootstrap.detect(frame)

        self.assertEqual(list(poses), [0])
        self.assertEqual(poses[0].joint_angles.shape, (20,))
        np.testing.assert_allclose(poses[0].wrist_xform[:3, 3], [0.0, 0.0, 450.0], atol=1e-4)

    def test_mediapipe_bootstrap_rejects_too_few_matches(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        left_pixels[7:] = np.nan
        right_pixels[7:] = np.nan
        detector = self.SequenceDetector(
            [
                HandDetection(left_pixels, "Right", 0.9),
                HandDetection(right_pixels, "Right", 0.9),
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            min_valid_landmarks=8,
        )

        self.assertEqual(bootstrap.detect(frame), {})

    def test_auto_bootstrap_rejects_view_handedness_disagreement(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        detector = self.SequenceDetector(
            [
                HandDetection(left_pixels, "Left", 0.9),
                HandDetection(right_pixels, "Right", 0.8),
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand="auto",
            max_reprojection_error_px=0.1,
        )

        self.assertEqual(bootstrap.detect(frame), {})

    def test_explicit_hand_tolerates_view_handedness_disagreement(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        detector = self.SequenceDetector(
            [
                HandDetection(left_pixels, "Left", 0.9),
                HandDetection(right_pixels, "Right", 0.8),
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand="right",
            max_reprojection_error_px=0.1,
        )

        self.assertEqual(list(bootstrap.detect(frame)), [1])


class CaptureTests(unittest.TestCase):
    def test_replace_latest_discards_queued_frame(self):
        queue = Queue(maxsize=1)
        replace_latest(queue, "old")
        replace_latest(queue, "new")

        self.assertEqual(queue.get_nowait(), "new")


class RealtimeEntrypointTests(unittest.TestCase):
    def test_preview_hand_label_uses_umetrack_hand_indices(self):
        from run_realtime_stereo import format_hand_labels

        self.assertEqual(format_hand_labels({}), "none")
        self.assertEqual(format_hand_labels({0: 2}), "left")
        self.assertEqual(format_hand_labels({1: 2}), "right")

    def test_parser_exposes_automatic_tracking_options(self):
        from run_realtime_stereo import build_arg_parser

        args = build_arg_parser().parse_args(
            [
                "--source", "realsense",
                "--bootstrap", "mediapipe",
                "--hand", "right",
                "--mediapipe-model", "hand.task",
                "--max-reprojection-error", "6.5",
                "--json-output",
            ]
        )

        self.assertEqual(args.hand, "right")
        self.assertEqual(args.mediapipe_model, "hand.task")
        self.assertEqual(args.max_reprojection_error, 6.5)
        self.assertTrue(args.json_output)

    def test_realsense_runtime_uses_capture_factory_calibration(self):
        from run_realtime_stereo import select_runtime_calibration

        expected = object()
        capture = type("Capture", (), {"calibration": expected})()
        args = type("Args", (), {"source": "realsense", "calibration": None})()

        self.assertIs(select_runtime_calibration(args, capture), expected)

    def test_invalid_crop_is_returned_as_failed_tracking_frame(self):
        from run_realtime_stereo import track_frame_safely

        class FakeTracker:
            def gen_crop_cameras(self, *args, **kwargs):
                raise ValueError("invalid focal geometry")

        result = track_frame_safely(
            FakeTracker(),
            type("Input", (), {"views": []})(),
            object(),
            object(),
            [0.0, 0.0],
            2,
        )

        self.assertEqual(result.hand_poses, {})

    def test_relocalization_cannot_switch_tracked_hand(self):
        from run_realtime_stereo import accept_relocalization

        left_pose = object()
        right_pose = object()
        self.assertEqual(accept_relocalization({0: left_pose}, {1: right_pose}), {})
        self.assertEqual(
            accept_relocalization({0: left_pose}, {0: left_pose}), {0: left_pose}
        )

    def test_capture_is_closed_when_calibration_setup_fails(self):
        from unittest.mock import patch

        from run_realtime_stereo import run_realtime

        class FakeCapture:
            calibration = None

            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        capture = FakeCapture()
        args = type("Args", (), {"source": "realsense"})()
        with patch("run_realtime_stereo.make_stereo_capture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "requires synchronized"):
                run_realtime(args)

        self.assertTrue(capture.closed)


class TrackingStateTests(unittest.TestCase):
    def test_three_tracking_failures_return_to_detecting(self):
        state = TrackingStateMachine(relocalize_interval=30, max_failures=3)
        state.on_detection(True)
        self.assertEqual(state.mode, TrackingMode.TRACKING)

        state.on_tracking(False)
        state.on_tracking(False)
        self.assertEqual(state.mode, TrackingMode.TRACKING)
        state.on_tracking(False)

        self.assertEqual(state.mode, TrackingMode.DETECTING)
        self.assertTrue(state.should_detect(frame_index=12))

    def test_tracking_requests_periodic_relocalization(self):
        state = TrackingStateMachine(relocalize_interval=30, max_failures=3)
        state.on_detection(True)

        self.assertFalse(state.should_detect(frame_index=29))
        self.assertTrue(state.should_detect(frame_index=30))


class OverlayTests(unittest.TestCase):
    def test_connections_follow_umetrack_landmark_order(self):
        self.assertIn((5, 20), HAND_CONNECTIONS)
        self.assertIn((20, 8), HAND_CONNECTIONS)
        self.assertIn((10, 1), HAND_CONNECTIONS)
        self.assertIn((19, 4), HAND_CONNECTIONS)
        self.assertNotIn((0, 1), HAND_CONNECTIONS)

    def test_projection_filters_points_behind_camera(self):
        intrinsics = FactoryIntrinsics(
            width=100,
            height=80,
            fx=50.0,
            fy=50.0,
            cx=50.0,
            cy=40.0,
            coeffs=(0.0, 0.0, 0.0, 0.0),
            model="kannala_brandt4",
        )
        camera = KannalaBrandt4CameraModel.from_factory(intrinsics)
        landmarks = np.array([[0.0, 0.0, 500.0], [0.0, 0.0, -500.0]])

        pixels, visible = project_landmarks(camera, landmarks)

        np.testing.assert_allclose(pixels[0], np.array([50.0, 40.0]))
        np.testing.assert_array_equal(visible, np.array([True, False]))

    def test_draw_landmarks_returns_overlay_without_mutating_source(self):
        image = np.zeros((80, 100), dtype=np.uint8)
        original = image.copy()
        pixels = np.column_stack(
            [np.linspace(20.0, 80.0, 21), np.linspace(20.0, 60.0, 21)]
        )

        rendered = draw_landmarks(image, pixels, np.ones(21, dtype=bool))

        np.testing.assert_array_equal(image, original)
        self.assertEqual(rendered.shape, (80, 100, 3))
        self.assertGreater(int(rendered.sum()), 0)


if __name__ == "__main__":
    unittest.main()
