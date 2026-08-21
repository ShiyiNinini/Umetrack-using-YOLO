import json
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
from lib.realtime.bootstrap import (
    HandDetection,
    MediaPipeStereoBootstrapDetector,
    confirmed_hand_indices,
)
from lib.realtime.capture import replace_latest
from lib.realtime.geometry import coarse_wrist_pose, triangulate_landmarks
from lib.realtime.overlay import (
    HAND_CONNECTIONS,
    HAND_STYLES,
    draw_landmarks,
    project_landmarks,
)
from lib.realtime.rectify import FisheyeDetectionRectifier
from lib.realtime.state import MultiHandTrackingCoordinator, TrackingMode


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

    def make_input_frame_and_pixels(self, offset=(0.0, 0.0, 0.0)):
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
        world += np.asarray(offset, dtype=np.float64)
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

    def test_missing_view_records_zero_detection_diagnostics(self):
        frame, _, right_pixels = self.make_input_frame_and_pixels()
        detector = self.SequenceDetector(
            [
                [],
                [HandDetection(right_pixels, "Left", 0.9)],
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(detector=detector)

        poses = bootstrap.detect(frame)

        self.assertEqual(poses, {})
        self.assertEqual(bootstrap.last_view_detection_counts, (0, 1))
        self.assertEqual(bootstrap.last_reprojection_errors_px, {})

    def test_auto_bootstrap_pairs_by_geometry_despite_label_disagreement(self):
        # Handedness labels are unreliable on fisheye greyscale; a stereo-
        # consistent pair must survive a label disagreement, indexed by the
        # higher-scoring view's label.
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
            min_valid_landmarks=8,
            max_reprojection_error_px=0.1,
        )

        self.assertEqual(list(bootstrap.detect(frame)), [0])

    def test_auto_bootstrap_returns_both_hands(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        _, far_left_pixels, far_right_pixels = self.make_input_frame_and_pixels(
            offset=(200.0, 0.0, 0.0)
        )
        detector = self.SequenceDetector(
            [
                [
                    HandDetection(left_pixels, "Left", 0.9),
                    HandDetection(far_left_pixels, "Right", 0.8),
                ],
                [
                    HandDetection(right_pixels, "Left", 0.9),
                    HandDetection(far_right_pixels, "Right", 0.8),
                ],
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand="auto",
            min_valid_landmarks=8,
            max_reprojection_error_px=0.1,
        )

        poses = bootstrap.detect(frame)

        self.assertEqual(sorted(poses), [0, 1])
        self.assertEqual(bootstrap.last_view_detection_counts, (2, 2))
        self.assertEqual(set(bootstrap.last_reprojection_errors_px), {0, 1})
        self.assertLess(bootstrap.last_reprojection_errors_px[0], 0.1)
        self.assertLess(bootstrap.last_reprojection_errors_px[1], 0.1)
        np.testing.assert_allclose(
            poses[0].wrist_xform[:3, 3], [0.0, 0.0, 450.0], atol=1e-4
        )
        np.testing.assert_allclose(
            poses[1].wrist_xform[:3, 3], [200.0, 0.0, 450.0], atol=1e-4
        )

    def test_duplicate_detection_of_one_hand_keeps_best_pose(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        detector = self.SequenceDetector(
            [
                [
                    HandDetection(left_pixels, "Left", 0.9),
                    HandDetection(left_pixels, "Right", 0.8),
                ],
                [
                    HandDetection(right_pixels, "Left", 0.9),
                    HandDetection(right_pixels, "Right", 0.8),
                ],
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


    def test_masked_second_pass_finds_missing_second_hand(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        _, far_left, far_right = self.make_input_frame_and_pixels(
            offset=(200.0, 0.0, 0.0)
        )
        # Normal passes only ever see the tracked hand; the second hand shows
        # up only in the masked passes.
        detector = self.SequenceDetector(
            [
                [HandDetection(left_pixels, "Left", 0.9)],
                [HandDetection(far_left, "Right", 0.8)],
                [HandDetection(right_pixels, "Left", 0.9)],
                [HandDetection(far_right, "Right", 0.8)],
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand="auto",
            min_valid_landmarks=8,
            max_reprojection_error_px=0.1,
        )
        known = {0: np.tile([0.0, 0.0, 450.0], (21, 1)) + np.random.default_rng(0).normal(0, 20, (21, 3))}

        poses = bootstrap.detect(frame, known_hand_landmarks=known)

        self.assertEqual(sorted(poses), [0, 1])
        np.testing.assert_allclose(
            poses[1].wrist_xform[:3, 3], [200.0, 0.0, 450.0], atol=1e-4
        )

    def test_no_masked_pass_when_view_already_sees_two_hands(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        _, far_left, far_right = self.make_input_frame_and_pixels(
            offset=(200.0, 0.0, 0.0)
        )
        detector = self.SequenceDetector(
            [
                [
                    HandDetection(left_pixels, "Left", 0.9),
                    HandDetection(far_left, "Right", 0.8),
                ],
                [
                    HandDetection(right_pixels, "Left", 0.9),
                    HandDetection(far_right, "Right", 0.8),
                ],
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand="auto",
            min_valid_landmarks=8,
            max_reprojection_error_px=0.1,
        )
        known = {0: np.tile([0.0, 0.0, 450.0], (21, 1))}

        # SequenceDetector would raise on a 3rd call; both hands per view means
        # no masked pass is issued.
        poses = bootstrap.detect(frame, known_hand_landmarks=known)

        self.assertEqual(sorted(poses), [0, 1])

    def test_stale_view_detection_fills_single_view_dropout(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        detector = self.SequenceDetector(
            [
                [HandDetection(left_pixels, "Left", 0.9)],
                [HandDetection(right_pixels, "Left", 0.8)],
                [],
                [HandDetection(right_pixels, "Left", 0.8)],
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand="auto",
            min_valid_landmarks=8,
            max_reprojection_error_px=0.1,
            stale_view_max_age=6,
        )

        self.assertEqual(list(bootstrap.detect(frame, frame_index=0)), [0])
        self.assertEqual(list(bootstrap.detect(frame, frame_index=3)), [0])

    def test_stale_view_detection_expires_beyond_max_age(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        detector = self.SequenceDetector(
            [
                [HandDetection(left_pixels, "Left", 0.9)],
                [HandDetection(right_pixels, "Left", 0.8)],
                [],
                [HandDetection(right_pixels, "Left", 0.8)],
            ]
        )
        bootstrap = MediaPipeStereoBootstrapDetector(
            detector=detector,
            hand="auto",
            min_valid_landmarks=8,
            max_reprojection_error_px=0.1,
            stale_view_max_age=6,
        )

        self.assertEqual(list(bootstrap.detect(frame, frame_index=0)), [0])
        self.assertEqual(bootstrap.detect(frame, frame_index=10), {})

    def test_confirmed_hand_indices_uses_single_view_wrist_proximity(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        cameras = [view.camera for view in frame.views]

        class Pose:
            pass

        pose = Pose()
        pose.wrist_xform = np.eye(4, dtype=np.float32)
        pose.wrist_xform[:3, 3] = [0.0, 0.0, 450.0]

        near = HandDetection(left_pixels, "Left", 0.9)
        confirmed = confirmed_hand_indices({0: pose}, [[near], []], cameras)
        self.assertEqual(confirmed, {0})

        far_pixels = left_pixels + 400.0
        far = HandDetection(far_pixels, "Left", 0.9)
        confirmed = confirmed_hand_indices({0: pose}, [[far], []], cameras)
        self.assertEqual(confirmed, set())

    def test_one_detection_cannot_confirm_two_collapsed_tracks(self):
        frame, left_pixels, right_pixels = self.make_input_frame_and_pixels()
        cameras = [view.camera for view in frame.views]

        class Pose:
            pass

        pose_a, pose_b = Pose(), Pose()
        for pose in (pose_a, pose_b):
            pose.wrist_xform = np.eye(4, dtype=np.float32)
            pose.wrist_xform[:3, 3] = [0.0, 0.0, 450.0]

        near = HandDetection(left_pixels, "Left", 0.9)
        confirmed = confirmed_hand_indices(
            {0: pose_a, 1: pose_b}, [[near], []], cameras
        )
        self.assertEqual(len(confirmed), 1)


class RectifyTests(unittest.TestCase):
    def make_fisheye_camera(self):
        return KannalaBrandt4CameraModel(
            848,
            800,
            (287.0, 287.0),
            (424.0, 400.0),
            (-0.01, 0.05, -0.049, 0.01),
        )

    def test_landmarks_map_back_to_fisheye_pixels(self):
        camera = self.make_fisheye_camera()
        rectifier = FisheyeDetectionRectifier(camera, fov_deg=100.0)
        world = np.array(
            [[0.0, 0.0, 450.0], [80.0, -40.0, 400.0], [-120.0, 60.0, 500.0]]
        )

        fisheye_pixels = camera.eye_to_window(camera.world_to_eye(world))
        pinhole_pixels = rectifier.pinhole.eye_to_window(
            rectifier.pinhole.world_to_eye(world)
        )
        mapped = rectifier.pixels_to_fisheye(pinhole_pixels)

        np.testing.assert_allclose(mapped, fisheye_pixels, atol=1e-6)

    def test_rectified_image_has_requested_shape(self):
        camera = self.make_fisheye_camera()
        rectifier = FisheyeDetectionRectifier(
            camera, width=320, height=240, fov_deg=90.0
        )
        image = np.random.default_rng(0).integers(
            0, 255, size=(800, 848), dtype=np.uint8
        )

        self.assertEqual(rectifier.rectify(image).shape, (240, 320))


class CaptureTests(unittest.TestCase):
    def test_replace_latest_discards_queued_frame(self):
        queue = Queue(maxsize=1)
        replace_latest(queue, "old")
        replace_latest(queue, "new")

        self.assertEqual(queue.get_nowait(), "new")


class RealtimeEntrypointTests(unittest.TestCase):
    def test_wrist_separation_requires_exactly_two_hands(self):
        from run_realtime_stereo import wrist_separation_mm

        self.assertIsNone(wrist_separation_mm({0: make_pose()}))
        self.assertAlmostEqual(
            wrist_separation_mm({0: make_pose(), 1: make_pose(x=200.0)}),
            200.0,
        )

    def test_tracking_diagnostics_format_and_json(self):
        from run_realtime_stereo import (
            diagnostics_to_jsonable,
            format_tracking_diagnostics,
        )

        status = format_tracking_diagnostics(
            view_detection_counts=(2, 1),
            reprojection_errors_px={0: 1.25},
            wrist_separation=200.0,
        )
        self.assertIn("det=2/1", status)
        self.assertIn("sep=200.0mm", status)
        self.assertIn("err=L:1.2", status)

        result = diagnostics_to_jsonable(
            view_detection_counts=(2, 1),
            reprojection_errors_px={0: 1.25},
            wrist_separation=200.0,
        )
        self.assertEqual(result["view_detection_counts"], [2, 1])
        self.assertEqual(result["reprojection_errors_px"], {"0": 1.25})
        self.assertEqual(result["wrist_separation_mm"], 200.0)

    def test_preview_renders_two_hand_styles(self):
        from run_realtime_stereo import (
            StereoFrame,
            input_frame_from_stereo,
            make_preview_image,
        )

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
        calibration = calibration_from_factory(
            intrinsics,
            intrinsics,
            FactoryExtrinsics(np.eye(3), np.array([-0.064, 0.0, 0.0])),
        )
        frame = StereoFrame(
            left=np.zeros((80, 100), dtype=np.uint8),
            right=np.zeros((80, 100), dtype=np.uint8),
            left_time=1.0,
            right_time=1.0,
        )
        input_frame = input_frame_from_stereo(frame, calibration)
        hand_landmarks = {
            0: np.tile([0.0, 0.0, 500.0], (21, 1)),
            1: np.tile([100.0, 0.0, 500.0], (21, 1)),
        }
        wrist_points = {
            0: np.array([0.0, 0.0, 500.0]),
            1: np.array([100.0, 0.0, 500.0]),
        }

        preview = make_preview_image(
            frame,
            input_frame,
            hand_counts={0: 2, 1: 2},
            landmark_sets=hand_landmarks,
            wrist_points=wrist_points,
        )

        self.assertTrue(np.any(np.all(preview == HAND_STYLES[0].color, axis=2)))
        self.assertTrue(np.any(np.all(preview == HAND_STYLES[1].color, axis=2)))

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

    def test_scale_calibrator_locks_median_scale(self):
        import os
        from types import SimpleNamespace

        from run_realtime_stereo import OnlineScaleCalibrator, load_generic_hand_model

        root = os.path.join(os.path.dirname(__file__), "..")
        hand_model = load_generic_hand_model(root)
        calibrator = OnlineScaleCalibrator(target_samples=4)

        result = SimpleNamespace(predicted_scales={0: 1.1, 1: 1.3})
        self.assertIsNone(calibrator.observe(result, hand_model))
        self.assertTrue(calibrator.calibrating)

        calibrated = calibrator.observe(result, hand_model)
        self.assertIsNotNone(calibrated)
        self.assertFalse(calibrator.calibrating)
        self.assertAlmostEqual(calibrator.scale, 1.2, places=6)
        np.testing.assert_allclose(
            calibrated.joint_rest_positions.numpy(),
            hand_model.joint_rest_positions.numpy() * 1.2,
            rtol=1e-5,
        )

    def test_scale_calibrator_disabled_with_zero_samples(self):
        from types import SimpleNamespace

        from run_realtime_stereo import OnlineScaleCalibrator

        calibrator = OnlineScaleCalibrator(target_samples=0)
        result = SimpleNamespace(predicted_scales={0: 1.5})

        self.assertFalse(calibrator.calibrating)
        self.assertIsNone(calibrator.observe(result, hand_model=None))
        self.assertIsNone(calibrator.scale)

    def test_kannala_brandt_calibration_json_round_trip(self):
        import tempfile

        from run_realtime_stereo import (
            calibration_to_jsonable,
            load_stereo_calibration,
        )

        intrinsics = FactoryIntrinsics(
            width=848,
            height=800,
            fx=287.0,
            fy=287.0,
            cx=424.0,
            cy=400.0,
            coeffs=(-0.01, 0.05, -0.049, 0.01),
            model="kannala_brandt4",
        )
        calibration = calibration_from_factory(
            intrinsics,
            intrinsics,
            FactoryExtrinsics(np.eye(3), np.array([-0.064, 0.0, 0.0])),
        )

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fp:
            json.dump(calibration_to_jsonable(calibration), fp)
            path = fp.name
        loaded = load_stereo_calibration(path)

        self.assertAlmostEqual(loaded.baseline_mm, calibration.baseline_mm, places=6)
        for original, restored in zip(calibration.cameras, loaded.cameras):
            self.assertEqual(type(restored).__name__, "KannalaBrandt4CameraModel")
            np.testing.assert_allclose(restored.coeffs, original.coeffs)
            np.testing.assert_allclose(
                restored.camera_to_world_xf, original.camera_to_world_xf, atol=1e-12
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


def make_pose(x=0.0, y=0.0, z=450.0):
    from lib.tracker.tracking_result import SingleHandPose

    wrist_xform = np.eye(4, dtype=np.float32)
    wrist_xform[:3, 3] = [x, y, z]
    return SingleHandPose(
        joint_angles=np.zeros(20, dtype=np.float32),
        wrist_xform=wrist_xform,
        hand_confidence=1.0,
    )


class TrackingCoordinatorTests(unittest.TestCase):
    def make_coordinator(self, **kwargs):
        defaults = dict(
            verify_interval=30,
            search_interval=10,
            max_misses=2,
            max_wrist_distance_mm=150.0,
        )
        defaults.update(kwargs)
        return MultiHandTrackingCoordinator(**defaults)

    def test_detection_cadence_scales_with_tracked_hands(self):
        state = self.make_coordinator()
        self.assertTrue(state.should_detect(frame_index=7, num_tracked=0))
        self.assertFalse(state.should_detect(frame_index=7, num_tracked=1))
        self.assertTrue(state.should_detect(frame_index=10, num_tracked=1))
        self.assertFalse(state.should_detect(frame_index=10, num_tracked=2))
        self.assertTrue(state.should_detect(frame_index=30, num_tracked=2))

    def test_mode_reflects_tracked_hand_count(self):
        state = self.make_coordinator()
        self.assertEqual(state.mode(0), TrackingMode.DETECTING)
        self.assertEqual(state.mode(1), TrackingMode.TRACKING)

    def test_confirmed_hand_keeps_previous_pose(self):
        state = self.make_coordinator()
        previous = {0: make_pose()}
        detected = {0: make_pose(x=40.0)}

        bootstrap, dropped = state.merge(previous, detected, detection_ran=True)

        self.assertIs(bootstrap[0], previous[0])
        self.assertEqual(dropped, set())

    def test_vanished_hand_is_dropped_after_max_misses(self):
        state = self.make_coordinator()
        previous = {0: make_pose()}

        bootstrap, dropped = state.merge(previous, {}, detection_ran=True)
        self.assertIn(0, bootstrap)
        self.assertEqual(dropped, set())

        bootstrap, dropped = state.merge(previous, {}, detection_ran=True)
        self.assertEqual(bootstrap, {})
        self.assertEqual(dropped, {0})

    def test_skipped_detection_frames_do_not_count_misses(self):
        state = self.make_coordinator()
        previous = {0: make_pose()}

        state.merge(previous, {}, detection_ran=True)
        for _ in range(5):
            bootstrap, dropped = state.merge(previous, {}, detection_ran=False)
            self.assertIn(0, bootstrap)
            self.assertEqual(dropped, set())

    def test_single_view_confirmation_keeps_hand_alive(self):
        state = self.make_coordinator()
        previous = {0: make_pose()}

        for _ in range(5):
            bootstrap, dropped = state.merge(
                previous, {}, detection_ran=True, confirmed={0}
            )
            self.assertIn(0, bootstrap)
            self.assertEqual(dropped, set())

    def test_new_hand_is_adopted_while_other_hand_tracked(self):
        state = self.make_coordinator()
        previous = {0: make_pose()}
        detected = {0: make_pose(x=10.0), 1: make_pose(x=200.0)}

        bootstrap, dropped = state.merge(previous, detected, detection_ran=True)

        self.assertEqual(set(bootstrap), {0, 1})
        self.assertIs(bootstrap[1], detected[1])
        self.assertEqual(dropped, set())

    def test_new_hand_too_close_to_existing_track_is_not_adopted(self):
        state = self.make_coordinator()
        previous = {0: make_pose()}
        detected = {0: make_pose(x=10.0), 1: make_pose(x=40.0)}

        bootstrap, dropped = state.merge(previous, detected, detection_ran=True)

        self.assertEqual(set(bootstrap), {0})
        self.assertEqual(dropped, set())

    def test_hand_switch_recovers_after_phantom_track(self):
        # Left hand leaves, right hand appears: the phantom left track must be
        # dropped after max_misses verifications while the right hand is
        # adopted immediately.
        state = self.make_coordinator()
        phantom = {0: make_pose()}
        detected = {1: make_pose(x=100.0)}

        bootstrap, dropped = state.merge(phantom, detected, detection_ran=True)
        self.assertEqual(set(bootstrap), {0, 1})

        bootstrap, dropped = state.merge(phantom, detected, detection_ran=True)
        self.assertEqual(set(bootstrap), {1})
        self.assertEqual(dropped, {0})

    def test_occluded_hand_resumes_with_original_index(self):
        state = self.make_coordinator(max_misses=1, suspend_frames=30)
        bootstrap, dropped = state.merge({1: make_pose()}, {}, detection_ran=True)
        self.assertEqual(bootstrap, {})
        self.assertEqual(dropped, {1})

        # Reappears near the suspension point but labelled as the other hand.
        detected = {0: make_pose(x=30.0)}
        bootstrap, dropped = state.merge({}, detected, detection_ran=True)

        self.assertEqual(set(bootstrap), {1})
        np.testing.assert_allclose(
            bootstrap[1].wrist_xform[:3, 0], -detected[0].wrist_xform[:3, 0]
        )
        np.testing.assert_allclose(
            bootstrap[1].wrist_xform[:3, 3], detected[0].wrist_xform[:3, 3]
        )

    def test_suspension_expires_after_ttl(self):
        state = self.make_coordinator(max_misses=1, suspend_frames=2)
        state.merge({1: make_pose()}, {}, detection_ran=True)
        for _ in range(2):
            state.merge({}, {}, detection_ran=True)

        detected = {0: make_pose(x=30.0)}
        bootstrap, _ = state.merge({}, detected, detection_ran=True)

        self.assertEqual(set(bootstrap), {0})

    def test_collapsed_tracks_drop_weaker_hand(self):
        state = self.make_coordinator(collapse_frames=3)
        previous = {0: make_pose(), 1: make_pose(x=20.0)}
        state._adoption_order = {0: 1, 1: 2}

        for _ in range(2):
            bootstrap, dropped = state.merge(previous, {}, detection_ran=False)
            self.assertEqual(set(bootstrap), {0, 1})
            self.assertEqual(dropped, set())

        bootstrap, dropped = state.merge(previous, {}, detection_ran=False)
        self.assertEqual(set(bootstrap), {0})
        self.assertEqual(dropped, {1})

    def test_separated_hands_never_trigger_collapse(self):
        state = self.make_coordinator(collapse_frames=2)
        previous = {0: make_pose(), 1: make_pose(x=300.0)}

        for _ in range(5):
            bootstrap, dropped = state.merge(previous, {}, detection_ran=False)
            self.assertEqual(set(bootstrap), {0, 1})
            self.assertEqual(dropped, set())

    def test_far_detection_reseeds_same_hand_after_max_misses(self):
        state = self.make_coordinator()
        previous = {0: make_pose()}
        far = {0: make_pose(x=400.0)}

        bootstrap, dropped = state.merge(previous, far, detection_ran=True)
        self.assertIs(bootstrap[0], previous[0])

        bootstrap, dropped = state.merge(previous, far, detection_ran=True)
        self.assertIs(bootstrap[0], far[0])
        self.assertEqual(dropped, {0})


class OverlayTests(unittest.TestCase):
    def test_hand_styles_use_distinct_colors_and_labels(self):
        self.assertEqual(HAND_STYLES[0].color, (0, 255, 0))
        self.assertEqual(HAND_STYLES[1].color, (127, 0, 255))
        self.assertEqual(HAND_STYLES[0].label, "L/0")
        self.assertEqual(HAND_STYLES[1].label, "R/1")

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

    def test_draw_landmarks_uses_supplied_color_and_wrist_label(self):
        image = np.zeros((80, 100), dtype=np.uint8)
        pixels = np.column_stack(
            [np.linspace(20.0, 80.0, 21), np.linspace(20.0, 60.0, 21)]
        )

        rendered = draw_landmarks(
            image,
            pixels,
            np.ones(21, dtype=bool),
            color=(255, 0, 255),
            label="R/1",
            label_pixel=np.array([20.0, 20.0]),
        )

        self.assertGreater(int(rendered[..., 0].sum()), 0)
        self.assertEqual(int(rendered[..., 1].sum()), 0)
        self.assertGreater(int(rendered[..., 2].sum()), 0)


if __name__ == "__main__":
    unittest.main()
