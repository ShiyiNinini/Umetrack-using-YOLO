import unittest
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from lib.common.camera import PinholePlaneCameraModel
from lib.tracker.tracker import InputFrame, ViewData
from lib.tracker.tracking_result import SingleHandPose


class PalmPreprocessingTests(unittest.TestCase):
    def test_anchor_layout_matches_mediapipe_palm_detector(self):
        from lib.realtime.palm import generate_palm_anchors

        anchors = generate_palm_anchors()

        self.assertEqual(anchors.shape, (2016, 4))
        np.testing.assert_allclose(anchors[0], [1 / 48, 1 / 48, 1.0, 1.0])
        self.assertEqual(len(np.unique(anchors[:1152, :2], axis=0)), 24 * 24)
        self.assertEqual(len(np.unique(anchors[1152:, :2], axis=0)), 12 * 12)

    def test_letterbox_round_trip_for_grayscale_image(self):
        from lib.realtime.palm import letterbox_image

        image = np.arange(100 * 200, dtype=np.uint8).reshape(100, 200)
        tensor, transform = letterbox_image(image)

        self.assertEqual(tensor.shape, (1, 192, 192, 3))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)
        source = np.array([[0.0, 0.0], [199.0, 99.0], [80.0, 40.0]])
        model = transform.source_to_model(source)
        np.testing.assert_allclose(transform.model_to_source(model), source, atol=1e-5)

    def test_extracts_only_palm_model_from_task_bundle(self):
        from lib.realtime.palm import extract_palm_model

        with tempfile.TemporaryDirectory() as temp_dir:
            task_path = Path(temp_dir) / "hand_landmarker.task"
            output_path = Path(temp_dir) / "hand_detector.tflite"
            with zipfile.ZipFile(task_path, "w") as bundle:
                bundle.writestr("hand_detector.tflite", b"palm-model")
                bundle.writestr("hand_landmarks_detector.tflite", b"landmarks")

            extracted = extract_palm_model(task_path, output_path)

            self.assertEqual(extracted, output_path.resolve())
            self.assertEqual(output_path.read_bytes(), b"palm-model")


class PalmDecodingTests(unittest.TestCase):
    def test_decode_maps_box_and_seven_keypoints_back_to_source(self):
        from lib.realtime.palm import (
            LetterboxTransform,
            decode_palm_outputs,
        )

        anchors = np.array([[0.5, 0.5, 1.0, 1.0]], dtype=np.float32)
        boxes = np.zeros((1, 18), dtype=np.float32)
        boxes[0, 2:4] = [96.0, 48.0]
        boxes[0, 4:] = np.tile([19.2, -19.2], 7)
        logits = np.array([[2.0]], dtype=np.float32)
        transform = LetterboxTransform(
            source_width=192,
            source_height=192,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            target_size=192,
        )

        detections = decode_palm_outputs(
            boxes,
            logits,
            anchors,
            transform,
            score_threshold=0.5,
            nms_iou=0.3,
        )

        self.assertEqual(len(detections), 1)
        detection = detections[0]
        np.testing.assert_allclose(detection.bbox, [48.0, 72.0, 144.0, 120.0])
        np.testing.assert_allclose(
            detection.keypoints, np.tile([115.2, 76.8], (7, 1)), atol=1e-4
        )
        self.assertAlmostEqual(detection.score, 1.0 / (1.0 + np.exp(-2.0)))

    def test_weighted_nms_merges_overlapping_detections(self):
        from lib.realtime.palm import PalmDetection, weighted_non_max_suppression

        first = PalmDetection(
            bbox=np.array([0.0, 0.0, 100.0, 100.0]),
            keypoints=np.zeros((7, 2)),
            score=0.9,
        )
        second = PalmDetection(
            bbox=np.array([10.0, 0.0, 110.0, 100.0]),
            keypoints=np.full((7, 2), 10.0),
            score=0.6,
        )

        merged = weighted_non_max_suppression([first, second], iou_threshold=0.3)

        self.assertEqual(len(merged), 1)
        np.testing.assert_allclose(merged[0].bbox, [4.0, 0.0, 104.0, 100.0])
        np.testing.assert_allclose(merged[0].keypoints, np.full((7, 2), 4.0))
        self.assertEqual(merged[0].score, 0.9)

    def test_litert_detector_finds_outputs_by_shape_not_order(self):
        from lib.realtime.palm import LiteRTPalmDetector

        class Interpreter:
            def __init__(self):
                self.tensors = {
                    9: np.full((1, 2016, 1), -100.0, np.float32),
                    4: np.zeros((1, 2016, 18), np.float32),
                }
                self.tensors[9][0, 0, 0] = 10.0

            def allocate_tensors(self):
                pass

            def get_input_details(self):
                return [{"index": 1, "shape": np.array([1, 192, 192, 3])}]

            def get_output_details(self):
                return [
                    {"index": 9, "shape": np.array([1, 2016, 1])},
                    {"index": 4, "shape": np.array([1, 2016, 18])},
                ]

            def set_tensor(self, index, value):
                self.input = (index, value)

            def invoke(self):
                self.invoked = True

            def get_tensor(self, index):
                return self.tensors[index]

        interpreter = Interpreter()
        detector = LiteRTPalmDetector("unused.tflite", interpreter=interpreter)
        detections = detector.detect(np.zeros((100, 200), np.uint8))

        self.assertTrue(interpreter.invoked)
        self.assertEqual(interpreter.input[1].shape, (1, 192, 192, 3))
        self.assertEqual(len(detections), 1)


class PalmStereoTests(unittest.TestCase):
    def make_stereo(self):
        left_xf = np.eye(4, dtype=np.float64)
        right_xf = np.eye(4, dtype=np.float64)
        right_xf[0, 3] = 64.0
        cameras = [
            PinholePlaneCameraModel(
                640, 480, (320.0, 320.0), (320.0, 240.0), [], left_xf
            ),
            PinholePlaneCameraModel(
                640, 480, (320.0, 320.0), (320.0, 240.0), [], right_xf
            ),
        ]
        frame = InputFrame(
            [
                ViewData(np.zeros((480, 640), np.uint8), cameras[0], 0.0),
                ViewData(np.zeros((480, 640), np.uint8), cameras[1], 0.0),
            ]
        )
        return cameras, frame

    @staticmethod
    def palm_world(center_x):
        return np.array(
            [
                [center_x, 35.0, 450.0],
                [center_x + 35.0, 0.0, 450.0],
                [center_x + 12.0, -35.0, 450.0],
                [center_x, -42.0, 450.0],
                [center_x - 12.0, -35.0, 450.0],
                [center_x - 35.0, 0.0, 450.0],
                [center_x, 0.0, 450.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def detection(camera, world, score=0.9):
        from lib.realtime.palm import PalmDetection

        pixels = camera.eye_to_window(camera.world_to_eye(world))
        return PalmDetection(
            bbox=np.concatenate((pixels.min(axis=0), pixels.max(axis=0))),
            keypoints=pixels,
            score=score,
        )

    def test_auto_initialization_requires_two_stereo_palms(self):
        from lib.realtime.palm_crop import PalmStereoBootstrapDetector

        cameras, frame = self.make_stereo()
        world = self.palm_world(100.0)

        class Detector:
            def detect(self, image):
                view_index = getattr(self, "view_index", 0)
                self.view_index = view_index + 1
                return [PalmStereoTests.detection(cameras[view_index], world)]

        detector = PalmStereoBootstrapDetector(Detector(), hand="auto")

        self.assertEqual(detector.detect(frame), {})

    def test_auto_initialization_uses_unmirrored_left_view_convention(self):
        from lib.realtime.palm_crop import PalmStereoBootstrapDetector

        cameras, frame = self.make_stereo()
        worlds = [self.palm_world(-120.0), self.palm_world(120.0)]

        class Detector:
            def detect(self, image):
                view_index = getattr(self, "view_index", 0)
                self.view_index = view_index + 1
                return [
                    PalmStereoTests.detection(cameras[view_index], world)
                    for world in worlds
                ]

        detector = PalmStereoBootstrapDetector(Detector(), hand="auto")
        poses = detector.detect(frame)

        self.assertEqual(set(poses), {0, 1})
        self.assertGreater(
            poses[0].wrist_xform[0, 3], poses[1].wrist_xform[0, 3]
        )
        self.assertEqual(set(detector.last_crop_cameras), {0, 1})
        self.assertEqual(set(detector.last_crop_cameras[0]), {0, 1})
        self.assertEqual(detector.last_crop_cameras[0][0].width, 96)
        self.assertEqual(detector.last_crop_cameras[0][0].height, 96)

    def test_known_umetrack_pose_keeps_identity_after_screen_order_changes(self):
        from lib.realtime.palm_crop import PalmStereoBootstrapDetector

        cameras, frame = self.make_stereo()
        worlds = [self.palm_world(-60.0), self.palm_world(60.0)]

        class Detector:
            def detect(self, image):
                view_index = getattr(self, "view_index", 0)
                self.view_index = view_index + 1
                return [
                    PalmStereoTests.detection(cameras[view_index], world)
                    for world in worlds
                ]

        previous = {}
        for hand_index, x in ((0, -58.0), (1, 58.0)):
            wrist = np.eye(4, dtype=np.float32)
            wrist[:3, 3] = [x, 35.0, 450.0]
            previous[hand_index] = SingleHandPose(
                np.zeros(20, np.float32), wrist, 1.0
            )
        detector = PalmStereoBootstrapDetector(Detector(), hand="auto")
        poses = detector.detect(frame, known_hand_poses=previous)

        self.assertLess(poses[0].wrist_xform[0, 3], poses[1].wrist_xform[0, 3])

    def test_unmatched_detection_uses_missing_index_when_one_hand_tracked(self):
        from lib.realtime.palm_crop import PalmStereoBootstrapDetector

        cameras, frame = self.make_stereo()
        new_hand = self.palm_world(-120.0)

        class Detector:
            def detect(self, image):
                view_index = getattr(self, "view_index", 0)
                self.view_index = view_index + 1
                return [
                    PalmStereoTests.detection(cameras[view_index], new_hand)
                ]

        wrist = np.eye(4, dtype=np.float32)
        wrist[:3, 3] = [120.0, 35.0, 450.0]
        known = {
            0: SingleHandPose(np.zeros(20, np.float32), wrist, 1.0)
        }
        detector = PalmStereoBootstrapDetector(Detector(), hand="auto")

        poses = detector.detect(frame, known_hand_poses=known)

        self.assertEqual(set(poses), {1})

    def test_expanded_palm_points_double_roi_about_center(self):
        from lib.realtime.palm_crop import expand_palm_points

        points = np.array([[0.0, 0.0, 450.0], [20.0, 10.0, 450.0]])
        expanded = expand_palm_points(points, scale=2.0)

        np.testing.assert_allclose(expanded.mean(axis=0), points.mean(axis=0))
        np.testing.assert_allclose(
            np.ptp(expanded, axis=0), 2.0 * np.ptp(points, axis=0)
        )


class PalmRuntimeTests(unittest.TestCase):
    def test_single_view_confirmation_expires_after_six_frames(self):
        from lib.realtime.palm_pipeline import PalmRuntimeCoordinator

        runtime = PalmRuntimeCoordinator(single_view_grace=6)

        for expected_age in range(1, 7):
            confirmed = runtime.filter_confirmed_views({0: 1})
            self.assertEqual(confirmed, {0})
            self.assertEqual(runtime.single_view_age[0], expected_age)
            self.assertTrue(runtime.needs_recovery_detection)
        self.assertEqual(runtime.filter_confirmed_views({0: 1}), set())
        self.assertEqual(runtime.single_view_age[0], 7)
        self.assertEqual(runtime.filter_confirmed_views({0: 2}), {0})
        self.assertEqual(runtime.single_view_age[0], 0)
        self.assertFalse(runtime.needs_recovery_detection)

    def test_runtime_reports_per_hand_tracking_metadata(self):
        from lib.realtime.palm_pipeline import PalmRuntimeCoordinator
        from lib.realtime.palm_crop import PalmTrackMetadata

        runtime = PalmRuntimeCoordinator(single_view_grace=6)
        runtime.single_view_age[0] = 7
        runtime.begin_detection(
            {
                0: PalmTrackMetadata(
                    score=0.85,
                    matched_views=2,
                    reprojection_error_px=1.25,
                )
            }
        )
        runtime.update_states(
            previous_hands=set(),
            tracked_hands={0},
            detection_ran=True,
            stereo_detected_hands={0},
        )

        metadata = runtime.json_for_hand(0)
        self.assertEqual(metadata["tracking_state"], "TRACKING")
        self.assertEqual(metadata["roi_source"], "palm")
        self.assertEqual(metadata["matched_views"], 2)
        self.assertAlmostEqual(metadata["palm_score"], 0.85)
        self.assertAlmostEqual(metadata["palm_reprojection_error_px"], 1.25)
        self.assertEqual(metadata["single_view_age"], 0)

        runtime.begin_frame()
        runtime.update_states(
            previous_hands={0},
            tracked_hands={0},
            detection_ran=False,
            stereo_detected_hands=set(),
        )
        self.assertEqual(runtime.json_for_hand(0)["roi_source"], "previous_pose")

    def test_tracking_uses_palm_crop_only_for_newly_seeded_hand(self):
        from lib.realtime.palm_pipeline import track_frame_with_palm_crops
        from lib.tracker.tracking_result import TrackingResult

        class Tracker:
            def gen_crop_cameras(self, *args, **kwargs):
                return {0: {0: "pose-0"}, 1: {0: "pose-1"}}

            def track_frame(self, input_frame, hand_model, crop_cameras):
                self.received = crop_cameras
                return TrackingResult()

        tracker = Tracker()
        track_frame_with_palm_crops(
            tracker=tracker,
            input_frame=object(),
            hand_model=object(),
            bootstrap_tracking={0: object(), 1: object()},
            camera_angles=[0.0, 0.0],
            min_num_crops=1,
            palm_crop_cameras={1: {0: "palm-1", 1: "palm-1-right"}},
            palm_seed_hands={1},
        )

        self.assertEqual(tracker.received[0], {0: "pose-0"})
        self.assertEqual(
            tracker.received[1], {0: "palm-1", 1: "palm-1-right"}
        )

    def test_tracker_can_reset_only_one_hand_history(self):
        from lib.tracker.tracker import HandTracker

        tracker = HandTracker.__new__(HandTracker)
        tracker._valid_tracking_history = np.array([True, True])

        tracker.reset_history([0])

        np.testing.assert_array_equal(
            tracker._valid_tracking_history, [False, True]
        )

    def test_counts_distinct_confirming_views_per_tracked_hand(self):
        from lib.realtime.bootstrap import confirmed_hand_view_counts
        from lib.realtime.palm import PalmDetection

        cameras, _ = PalmStereoTests().make_stereo()
        wrist_world = np.array([20.0, 0.0, 450.0])
        wrist = np.eye(4, dtype=np.float32)
        wrist[:3, 3] = wrist_world
        tracked = {
            0: SingleHandPose(np.zeros(20, np.float32), wrist, 1.0)
        }
        detections = []
        for camera in cameras:
            pixel = camera.eye_to_window(camera.world_to_eye(wrist_world))
            keypoints = np.tile(pixel, (7, 1))
            detections.append(
                [PalmDetection(np.r_[pixel - 10, pixel + 10], keypoints, 0.9)]
            )

        self.assertEqual(
            confirmed_hand_view_counts(tracked, detections, cameras, radius_px=20),
            {0: 2},
        )

    def test_cli_defaults_to_palm_and_exposes_palm_parameters(self):
        from run_realtime_stereo import build_arg_parser

        args = build_arg_parser().parse_args([])

        self.assertEqual(args.bootstrap, "palm")
        self.assertTrue(args.palm_model.endswith("hand_detector.tflite"))
        self.assertEqual(args.palm_nms_iou, 0.3)
        self.assertEqual(args.palm_roi_scale, 2.0)
        self.assertEqual(args.palm_max_reprojection_error, 12.0)
        self.assertEqual(args.single_view_grace, 6)

    def test_tracking_json_includes_palm_runtime_fields_per_hand(self):
        import os

        from run_realtime_stereo import (
            load_generic_hand_model,
            tracking_to_jsonable,
        )
        from lib.tracker.tracking_result import TrackingResult

        wrist = np.eye(4, dtype=np.float32)
        wrist[:3, 3] = [0.0, 0.0, 450.0]
        pose = SingleHandPose(np.zeros(20, np.float32), wrist, 1.0)
        result = TrackingResult(hand_poses={0: pose}, num_views={0: 2})
        model = load_generic_hand_model(
            os.path.join(os.path.dirname(__file__), "..")
        )

        record = tracking_to_jsonable(
            result,
            model,
            hand_metadata={
                0: {
                    "tracking_state": "TRACKING",
                    "roi_source": "palm",
                    "palm_score": 0.9,
                    "matched_views": 2,
                    "palm_reprojection_error_px": 1.0,
                    "single_view_age": 0,
                }
            },
        )

        hand = record["hands"]["0"]
        self.assertEqual(hand["tracking_state"], "TRACKING")
        self.assertEqual(hand["roi_source"], "palm")
        self.assertEqual(hand["matched_views"], 2)

    def test_preview_draws_palm_roi_on_both_views(self):
        from run_realtime_stereo import (
            StereoFrame,
            input_frame_from_stereo,
            make_preview_image,
        )
        from lib.realtime.calibration import (
            FactoryExtrinsics,
            FactoryIntrinsics,
            calibration_from_factory,
        )

        intrinsics = FactoryIntrinsics(
            100,
            80,
            50.0,
            50.0,
            50.0,
            40.0,
            (0.0, 0.0, 0.0, 0.0),
            "kannala_brandt4",
        )
        calibration = calibration_from_factory(
            intrinsics,
            intrinsics,
            FactoryExtrinsics(np.eye(3), np.array([-0.064, 0.0, 0.0])),
        )
        frame = StereoFrame(
            np.zeros((80, 100), np.uint8),
            np.zeros((80, 100), np.uint8),
            1.0,
            1.0,
        )

        preview = make_preview_image(
            frame,
            input_frame_from_stereo(frame, calibration),
            {},
            palm_roi_boxes={
                0: {
                    0: np.array([10.0, 10.0, 30.0, 30.0]),
                    1: np.array([20.0, 10.0, 40.0, 30.0]),
                }
            },
            palm_states={0: "DETECTING"},
        )

        self.assertTrue(np.any(preview[10:31, 10:31]))
        self.assertTrue(np.any(preview[10:31, 120:141]))


if __name__ == "__main__":
    unittest.main()
