import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import lib.realtime.obb_crop as obb_crop
from lib.realtime.yolo_obb import (
    EXPECTED_NAMES,
    ObbDetection,
    YoloObbDetector,
    detections_from_result,
    validate_obb_model,
)
from lib.realtime.calibration import FactoryIntrinsics, KannalaBrandt4CameraModel
from lib.realtime.obb_crop import crop_camera_from_obb, sample_obb_boundary
from lib.tracker.tracker import _warp_image


class FakeTensor:
    """Small tensor double that matches the conversion chain used by Ultralytics."""

    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FakeObb:
    def __init__(self, corners, classes, confidences):
        self.xyxyxyxy = FakeTensor(corners)
        self.cls = FakeTensor(classes)
        self.conf = FakeTensor(confidences)


class FakeResult:
    def __init__(self, obb):
        self.obb = obb


class FakeModel:
    def __init__(self, *, task="obb", names=None, results=None):
        self.task = task
        self.names = EXPECTED_NAMES if names is None else names
        self.results = [] if results is None else results
        self.predict_calls = []

    def predict(self, images, **kwargs):
        self.predict_calls.append((images, kwargs))
        return self.results


class YoloObbPipelineTests(unittest.TestCase):
    def _source_camera(self):
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = (17.0, -4.0, 9.0)
        return KannalaBrandt4CameraModel.from_factory(
            FactoryIntrinsics(
                width=848,
                height=800,
                fx=285.0,
                fy=286.0,
                cx=424.0,
                cy=400.0,
                coeffs=(0.01, -0.001, 0.0001, -0.00001),
                model="kannala_brandt4",
            ),
            camera_to_world_xf=transform,
        )

    def _dense_visible_boundary(self, source, corners, margin, samples_per_edge=257):
        polygon = obb_crop.clip_expanded_obb_polygon(
            corners, margin, source.width, source.height
        )
        samples = np.concatenate(
            [
                start + (end - start) * np.linspace(0.0, 1.0, samples_per_edge)[:, None]
                for start, end in zip(polygon, np.roll(polygon, -1, axis=0))
            ]
        )
        rays = source.window_to_eye(samples)
        return samples[rays[:, 2] > 1e-4]

    def _assert_crop_contains_source_pixels(self, source, crop, pixels):
        rays = source.window_to_eye(pixels)
        points = source.eye_to_world(rays * 1000.0)
        projected = crop.eye_to_window(crop.world_to_eye(points))
        self.assertTrue(np.all(np.isfinite(projected)))
        self.assertGreaterEqual(projected[:, 0].min(), -1e-4)
        self.assertLessEqual(projected[:, 0].max(), crop.width - 1.0 + 1e-4)
        self.assertGreaterEqual(projected[:, 1].min(), -1e-4)
        self.assertLessEqual(projected[:, 1].max(), crop.height - 1.0 + 1e-4)

    def test_crop_camera_contains_dense_curved_kb4_boundary(self):
        source = self._source_camera()
        corners = np.array(
            [
                [417.7716664499849, 231.70570637966932],
                [438.07057332153073, 45.11069600479571],
                [581.0619175897169, 60.6661386444769],
                [560.7630107181711, 247.2611490193505],
            ]
        )

        crop = crop_camera_from_obb(source, corners, (96, 96), 0, 0.0)
        dense = self._dense_visible_boundary(source, corners, 1.4)

        self._assert_crop_contains_source_pixels(source, crop, dense)

    def test_clips_expanded_polygon_at_image_edges_and_fits_all_visible_boundary(self):
        source = self._source_camera()
        corners = np.array([[-100.0, 330.0], [300.0, 150.0], [300.0, 650.0], [-100.0, 470.0]])

        polygon = obb_crop.clip_expanded_obb_polygon(corners, 1.0, source.width, source.height)
        crop = crop_camera_from_obb(source, corners, (96, 96), 0, 0.0, margin=1.0)

        self.assertGreaterEqual(len(polygon), 4)
        self.assertTrue(np.any(np.all(np.isclose(polygon, [0.0, 285.0]), axis=1)))
        self.assertTrue(np.any(np.all(np.isclose(polygon, [0.0, 515.0]), axis=1)))
        self._assert_crop_contains_source_pixels(
            source, crop, self._dense_visible_boundary(source, corners, 1.0)
        )

    def test_truncates_back_facing_margin_without_rejecting_visible_original_obb(self):
        source = self._source_camera()
        corners = np.array([[100.0, 250.0], [220.0, 250.0], [220.0, 370.0], [100.0, 370.0]])
        expanded = corners.mean(axis=0) + 2.4 * (corners - corners.mean(axis=0))

        self.assertGreater(source.window_to_eye(corners)[:, 2].min(), 1e-4)
        self.assertLess(source.window_to_eye(expanded)[:, 2].min(), 0.0)
        crop = crop_camera_from_obb(source, corners, (96, 96), 0, 0.0, margin=2.4)

        self._assert_crop_contains_source_pixels(
            source, crop, self._dense_visible_boundary(source, corners, 2.4)
        )

    def test_crop_accepts_mostly_outside_visible_intersection_and_rejects_empty_clip(self):
        source = self._source_camera()
        visible = np.array([[-180.0, 350.0], [140.0, 300.0], [120.0, 500.0], [-180.0, 550.0]])
        outside = np.array([[-220.0, 300.0], [-100.0, 300.0], [-100.0, 500.0], [-220.0, 500.0]])

        crop = crop_camera_from_obb(source, visible, (96, 96), 0, 0.0)

        self._assert_crop_contains_source_pixels(
            source, crop, self._dense_visible_boundary(source, visible, 1.4)
        )
        with self.assertRaisesRegex(ValueError, "clip|span|area|polygon"):
            crop_camera_from_obb(source, outside, (96, 96), 0, 0.0)

    def test_crop_preserves_rotated_source_center_and_warps_nonblack_content(self):
        source = self._source_camera()
        angle = 0.35
        source.camera_to_world_xf[:3, :3] = np.array(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        corners = np.array([[320.0, 300.0], [470.0, 310.0], [460.0, 450.0], [310.0, 440.0]])

        crop = crop_camera_from_obb(source, corners, (96, 96), 0, 0.0)
        warped = _warp_image(
            source, crop, np.tile(np.arange(source.width, dtype=np.uint8), (source.height, 1))
        )

        np.testing.assert_allclose(crop.camera_to_world_xf[:3, 3], source.camera_to_world_xf[:3, 3])
        self.assertGreater(np.count_nonzero(warped), warped.size // 2)

    def test_crop_dense_boundary_property_for_deterministic_edge_obbs(self):
        source = self._source_camera()
        rng = np.random.default_rng(20260813)
        cases = []
        for center in ((180.0, 320.0), (300.0, 180.0), (500.0, 320.0), (660.0, 510.0)):
            width, height = rng.uniform(55.0, 100.0, 2)
            angle = rng.uniform(-0.8, 0.8)
            box = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * (width, height)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            cases.append(box @ rotation.T + center)
        for corners in cases:
            with self.subTest(corners=corners):
                crop = crop_camera_from_obb(source, corners, (96, 96), 0, 0.0)
                self._assert_crop_contains_source_pixels(
                    source, crop, self._dense_visible_boundary(source, corners, 1.4)
                )

    def test_samples_expanded_obb_corners_midpoints_and_center_in_order(self):
        corners = np.array([[400, 360], [440, 360], [440, 400], [400, 400]])

        samples = sample_obb_boundary(corners, margin=1.5, width=848, height=800)

        expected = np.array(
            [
                [390, 350], [450, 350], [450, 410], [390, 410],
                [420, 350], [450, 380], [420, 410], [390, 380], [420, 380],
            ],
            dtype=np.float64,
        )
        self.assertEqual(samples.shape, (9, 2))
        self.assertEqual(samples.dtype, np.float64)
        np.testing.assert_allclose(samples, expected)

    def test_samples_clamped_expanded_original_diagnostic_geometry_after_clip(self):
        corners = np.array([[-100.0, 330.0], [300.0, 150.0], [300.0, 650.0], [-100.0, 470.0]])

        samples = sample_obb_boundary(corners, 1.0, 848, 800)

        expected = np.array(
            [
                [0.0, 330.0], [300.0, 150.0], [300.0, 650.0], [0.0, 470.0],
                [100.0, 240.0], [300.0, 400.0], [100.0, 560.0], [0.0, 400.0],
                [100.0, 400.0],
            ]
        )
        np.testing.assert_allclose(samples, expected)

    def test_sampling_rejects_invalid_geometry_parameters_and_clamped_degeneracy(self):
        valid = np.array([[400, 360], [440, 360], [440, 400], [400, 400]])
        invalid_corners = [
            np.zeros((4, 3)),
            np.array([[0, 0], [1, 0], [2, 0], [3, 0]]),
            np.array([[0, 0], [4, 4], [0, 4], [4, 0]]),
            np.array([[0, 0], [4, 0], [4, 0], [0, 4]]),
            np.array([[np.nan, 0], [4, 0], [4, 4], [0, 4]]),
            np.array([[False, False], [True, False], [True, True], [False, True]]),
            np.array([[0 + 1j, 0], [4 + 1j, 0], [4 + 1j, 4], [0 + 1j, 4]]),
        ]
        for corners in invalid_corners:
            with self.subTest(corners=corners):
                with self.assertRaisesRegex(ValueError, "corners|quadrilateral"):
                    sample_obb_boundary(corners, 1.4, 848, 800)
        for margin in (True, "bad", np.nan, np.inf, 0, -1):
            with self.subTest(margin=margin):
                with self.assertRaisesRegex(ValueError, "margin"):
                    sample_obb_boundary(valid, margin, 848, 800)
        for width, height in ((True, 800), (848.0, 800), (848, 0), (848, "800")):
            with self.subTest(width=width, height=height):
                with self.assertRaisesRegex(ValueError, "width|height"):
                    sample_obb_boundary(valid, 1.4, width, height)
        with self.assertRaisesRegex(ValueError, "clip|span|degenerate|collapsed|intersection"):
            sample_obb_boundary(np.array([[-20, -20], [-10, -20], [-10, -10], [-20, -10]]), 1.4, 848, 800)
        with self.assertRaisesRegex(ValueError, "span|collapsed|degenerate"):
            sample_obb_boundary(
                np.array([[-5.0, 0.0], [1.0, 2.0], [1.5, 10.0], [-4.0, 8.0]]),
                1.0,
                3,
                12,
            )

    def test_sampling_accepts_positive_shrinking_margin(self):
        corners = np.array([[400.0, 360.0], [440.0, 360.0], [440.0, 400.0], [400.0, 400.0]])

        samples = sample_obb_boundary(corners, 0.99, 848, 800)

        np.testing.assert_allclose(samples[0], [400.2, 360.2])

    def test_sampling_clamps_near_edge_without_collapsing(self):
        samples = sample_obb_boundary(
            np.array([[0, 40], [20, 30], [30, 70], [5, 80]]), 1.4, 848, 800
        )

        self.assertGreaterEqual(samples[:, 0].min(), 0.0)
        self.assertGreaterEqual(samples[:, 1].min(), 0.0)
        self.assertLessEqual(samples[:, 0].max(), 847.0)
        self.assertLessEqual(samples[:, 1].max(), 799.0)
        self.assertTrue(np.any(samples[:, 0] == 0.0))

    def test_crop_camera_contains_expanded_boundary_and_preserves_source_center(self):
        source = self._source_camera()
        corners = np.array([[380, 330], [470, 350], [450, 440], [360, 420]])
        samples = sample_obb_boundary(corners, 1.4, source.width, source.height)

        crop = crop_camera_from_obb(source, corners, (96, 96), 0, 0.0)
        pixels = crop.eye_to_window(
            crop.world_to_eye(source.eye_to_world(source.window_to_eye(samples) * 1000.0))
        )

        self.assertEqual((crop.width, crop.height), (96, 96))
        self.assertEqual(type(crop).__name__, "PinholePlaneCameraModel")
        np.testing.assert_allclose(
            crop.camera_to_world_xf[:3, 3], source.camera_to_world_xf[:3, 3], atol=1e-8
        )
        self.assertTrue(np.all(np.isfinite(pixels)))
        self.assertGreaterEqual(pixels.min(), -1e-6)
        self.assertLessEqual(pixels.max(), 95.0 + 1e-6)

    def test_crop_camera_mirrors_only_the_right_hand(self):
        source = self._source_camera()
        corners = np.array([[380, 360], [460, 360], [460, 440], [380, 440]])
        left = crop_camera_from_obb(source, corners, (96, 96), 0, 0.0)
        right = crop_camera_from_obb(source, corners, (96, 96), 1, 0.0)
        source_pair = np.array([[400.0, 400.0], [440.0, 400.0]])
        world_pair = source.eye_to_world(source.window_to_eye(source_pair) * 1000.0)
        left_pair = left.eye_to_window(left.world_to_eye(world_pair))
        right_pair = right.eye_to_window(right.world_to_eye(world_pair))

        self.assertGreater(left_pair[1, 0], left_pair[0, 0])
        self.assertLess(right_pair[1, 0], right_pair[0, 0])

    def test_crop_camera_supports_near_edge_obb_and_actual_warp(self):
        source = self._source_camera()
        corners = np.array([[100, 300], [160, 290], [170, 370], [105, 380]])

        crop = crop_camera_from_obb(source, corners, (96, 96), 0, 0.2)
        warped = _warp_image(
            source,
            crop,
            np.tile(np.arange(source.width, dtype=np.uint8), (source.height, 1)),
        )

        self.assertEqual(warped.shape, (96, 96))
        self.assertTrue(np.all(np.isfinite(warped)))

    def test_crop_camera_rejects_invalid_contract_and_bad_calibrated_rays(self):
        source = self._source_camera()
        corners = np.array([[380, 360], [460, 360], [460, 440], [380, 440]])
        for hand_index in (True, -1, 2, 0.0, "0"):
            with self.subTest(hand_index=hand_index):
                with self.assertRaisesRegex(ValueError, "hand_index"):
                    crop_camera_from_obb(source, corners, (96, 96), hand_index, 0.0)
        for output_size in (
            [96, 96],
            np.array([96, 96]),
            (96,),
            (96, True),
            (96.0, 96),
            (0, 96),
            (96, "96"),
        ):
            with self.subTest(output_size=output_size):
                with self.assertRaisesRegex(ValueError, "output_size"):
                    crop_camera_from_obb(source, corners, output_size, 0, 0.0)
        for angle in (True, "bad", np.nan, np.inf):
            with self.subTest(angle=angle):
                with self.assertRaisesRegex(ValueError, "camera_angle"):
                    crop_camera_from_obb(source, corners, (96, 96), 0, angle)

        class BadRayCamera:
            width = 848
            height = 800
            camera_to_world_xf = np.eye(4)

            def __init__(self, rays):
                self.rays = rays

            def window_to_eye(self, samples):
                return np.tile(self.rays[0], (len(samples), 1))

        invalid_rays = [
            np.zeros((9, 3)),
            np.tile(np.array([0.0, 0.0, -1.0]), (9, 1)),
        ]
        for rays in invalid_rays:
            with self.subTest(rays=rays):
                with self.assertRaisesRegex(ValueError, "forward"):
                    crop_camera_from_obb(BadRayCamera(rays), corners, (96, 96), 0, 0.0)
    def test_expected_names_are_the_exact_stereo_hand_contract(self):
        self.assertEqual(EXPECTED_NAMES, {0: "left_hand", 1: "right_hand"})

    def test_parses_native_corners_and_class_is_soft_hand_hint(self):
        result = FakeResult(
            FakeObb([[[10, 20], [30, 20], [30, 40], [10, 40]]], [1], [0.8])
        )

        detections = detections_from_result(result, view_index=0, confidence=0.25)

        self.assertEqual(len(detections), 1)
        detection = detections[0]
        self.assertEqual(detection.view_index, 0)
        self.assertEqual(detection.class_id, 1)
        self.assertEqual(detection.hand_hint, 1)
        self.assertEqual(detection.confidence, 0.8)
        np.testing.assert_array_equal(
            detection.corners,
            np.array([[10, 20], [30, 20], [30, 40], [10, 40]], dtype=np.float64),
        )
        np.testing.assert_array_equal(detection.center, np.array([20.0, 30.0]))
        self.assertAlmostEqual(detection.diagonal, np.hypot(20.0, 20.0))

    def test_detection_is_frozen_with_readonly_float64_geometry(self):
        detection = ObbDetection(0, 1, 1, 0.75, [[0, 0], [4, 0], [4, 3], [0, 3]])

        self.assertEqual(detection.corners.shape, (4, 2))
        self.assertEqual(detection.corners.dtype, np.float64)
        self.assertEqual(detection.center.dtype, np.float64)
        self.assertIsInstance(detection.diagonal, np.float64)
        with self.assertRaises(AttributeError):
            detection.class_id = 0
        with self.assertRaises(ValueError):
            detection.corners[0, 0] = 8

    def test_detection_corners_do_not_alias_the_constructor_input(self):
        source = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], dtype=np.float64)
        detection = ObbDetection(0, 1, 1, 0.75, source)

        source[0, 0] = 99

        self.assertEqual(detection.corners[0, 0], 0.0)
        self.assertFalse(detection.corners.flags.writeable)

    def test_returns_empty_when_result_has_no_obb(self):
        self.assertEqual(detections_from_result(FakeResult(None), 1, 0.25), [])

    def test_filters_low_confidence_orders_and_caps_detections(self):
        corners = [
            [[0, 0], [4, 0], [4, 4], [0, 4]],
            [[10, 0], [14, 0], [14, 4], [10, 4]],
            [[20, 0], [24, 0], [24, 4], [20, 4]],
            [[30, 0], [34, 0], [34, 4], [30, 4]],
        ]
        result = FakeResult(FakeObb(corners, [0, 1, 0, 1], [0.3, 0.9, 0.8, 0.1]))

        detections = detections_from_result(result, 0, 0.25)

        self.assertEqual([item.confidence for item in detections], [0.9, 0.8])
        self.assertEqual([item.class_id for item in detections], [1, 0])

    def test_filters_unknown_class(self):
        result = FakeResult(
            FakeObb(
                [
                    [[0, 0], [4, 0], [4, 4], [0, 4]],
                    [[10, 0], [14, 0], [14, 4], [10, 4]],
                ],
                [8, 0],
                [0.99, 0.5],
            )
        )

        detections = detections_from_result(result, 0, 0.25)

        self.assertEqual([item.class_id for item in detections], [0])

    def test_filters_fractional_and_nonfinite_class_values_before_conversion(self):
        corners = [
            [[0, 0], [4, 0], [4, 4], [0, 4]],
            [[10, 0], [14, 0], [14, 4], [10, 4]],
            [[20, 0], [24, 0], [24, 4], [20, 4]],
            [[30, 0], [34, 0], [34, 4], [30, 4]],
        ]
        result = FakeResult(FakeObb(corners, [0.5, np.nan, np.inf, 1.0], [0.9] * 4))

        detections = detections_from_result(result, 0, 0.25)

        self.assertEqual([item.class_id for item in detections], [1])

    def test_filters_boolean_class_values_as_nonclass_labels(self):
        result = FakeResult(
            FakeObb([[[0, 0], [4, 0], [4, 4], [0, 4]]], [True], [0.9])
        )

        self.assertEqual(detections_from_result(result, 0, 0.25), [])

    def test_rejects_nonnumeric_class_tensor(self):
        result = FakeResult(
            FakeObb([[[0, 0], [4, 0], [4, 4], [0, 4]]], ["left"], [0.9])
        )

        with self.assertRaisesRegex(ValueError, "class.*numeric"):
            detections_from_result(result, 0, 0.25)

    def test_filters_nonfinite_degenerate_and_self_intersecting_corners(self):
        result = FakeResult(
            FakeObb(
                [
                    [[np.nan, 0], [4, 0], [4, 4], [0, 4]],
                    [[0, 0], [4, 0], [8, 0], [12, 0]],
                    [[0, 0], [4, 4], [0, 4], [4, 0]],
                    [[10, 0], [14, 0], [14, 4], [10, 4]],
                ],
                [0, 0, 1, 1],
                [0.9, 0.9, 0.9, 0.8],
            )
        )

        detections = detections_from_result(result, 1, 0.25)

        self.assertEqual(len(detections), 1)
        np.testing.assert_array_equal(
            detections[0].corners,
            np.array([[10, 0], [14, 0], [14, 4], [10, 4]], dtype=np.float64),
        )

    def test_filters_duplicate_collinear_self_touching_and_overlapping_quadrilaterals(self):
        result = FakeResult(
            FakeObb(
                [
                    [[0, 0], [4, 0], [4, 0], [0, 4]],
                    [[10, 0], [14, 0], [18, 0], [10, 4]],
                    [[20, 0], [24, 0], [20, 0], [20, 4]],
                    [[30, 0], [34, 0], [32, 0], [30, 4]],
                    [[40, 0], [44, 0], [44, 4], [40, 4]],
                    [[50, 4], [54, 4], [54, 0], [50, 0]],
                ],
                [0, 0, 0, 0, 1, 0],
                [0.9] * 6,
            )
        )

        detections = detections_from_result(result, 0, 0.25)

        self.assertEqual(len(detections), 2)
        np.testing.assert_array_equal(detections[0].corners, np.array([[40, 0], [44, 0], [44, 4], [40, 4]], dtype=np.float64))
        np.testing.assert_array_equal(detections[1].corners, np.array([[50, 4], [54, 4], [54, 0], [50, 0]], dtype=np.float64))

    def test_rejects_malformed_obb_shapes_and_inconsistent_counts(self):
        cases = [
            (np.zeros(8), np.array([0]), np.array([0.9])),
            (np.zeros((1, 8)), np.array([0]), np.array([0.9])),
            (np.zeros((1, 4, 3)), np.array([0]), np.array([0.9])),
            (np.zeros((1, 4, 2)), np.array([0, 1]), np.array([0.9, 0.8])),
        ]
        for corners, classes, confidences in cases:
            with self.subTest(shape=np.shape(corners), class_count=len(classes)):
                with self.assertRaisesRegex(ValueError, "shape|counts"):
                    detections_from_result(FakeResult(FakeObb(corners, classes, confidences)), 0, 0.25)

    def test_accepts_empty_well_shaped_obb_arrays(self):
        result = FakeResult(FakeObb(np.empty((0, 4, 2)), np.empty(0), np.empty(0)))
        self.assertEqual(detections_from_result(result, 0, 0.25), [])

    def test_parses_real_torch_tensors(self):
        import torch

        class TorchObb:
            xyxyxyxy = torch.tensor([[[0, 0], [4, 0], [4, 4], [0, 4]]])
            cls = torch.tensor([0.0])
            conf = torch.tensor([0.9])

        detections = detections_from_result(FakeResult(TorchObb()), 1, 0.25)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].view_index, 1)

    def test_rejects_wrong_model_task_and_class_mapping(self):
        with self.assertRaisesRegex(ValueError, r"task.*detect"):
            validate_obb_model(FakeModel(task="detect"))
        with self.assertRaisesRegex(ValueError, r"names.*hand"):
            validate_obb_model(FakeModel(names={0: "hand"}))

    def test_accepts_normalized_string_integer_model_names_and_returns_model(self):
        model = FakeModel(names={"0": "left_hand", "1": "right_hand"})
        self.assertIs(validate_obb_model(model), model)

    def test_rejects_lossy_or_ambiguous_model_name_maps(self):
        invalid_maps = [
            {False: "left_hand", 1: "right_hand"},
            {0.0: "left_hand", 1: "right_hand"},
            {np.nan: "left_hand", 1: "right_hand"},
            {" 0": "left_hand", "1": "right_hand"},
            {"+0": "left_hand", "1": "right_hand"},
            {"00": "left_hand", "1": "right_hand"},
            {"0.0": "left_hand", "1": "right_hand"},
            {0: "wrong", "0": "left_hand", 1: "right_hand"},
            {0: object(), 1: "right_hand"},
            {0: "left_hand", 1: "right_hand", 2: "other"},
        ]
        for names in invalid_maps:
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, "names|key|value|extra|duplicate"):
                    validate_obb_model(FakeModel(names=names))

    def test_accepts_integer_and_numpy_integer_model_name_keys(self):
        model = FakeModel(names={np.int64(0): "left_hand", np.int32(1): "right_hand"})
        self.assertIs(validate_obb_model(model), model)

    def test_public_parser_rejects_invalid_confidence_and_view_index(self):
        result = FakeResult(
            FakeObb([[[0, 0], [4, 0], [4, 4], [0, 4]]], [0], [0.9])
        )
        for confidence in (True, "bad", np.nan, np.inf, -0.1, 1.1):
            with self.subTest(confidence=confidence):
                with self.assertRaisesRegex(ValueError, "confidence"):
                    detections_from_result(result, 0, confidence)
        for view_index in (True, 0.0, 0.5, 2, -1, "0"):
            with self.subTest(view_index=view_index):
                with self.assertRaisesRegex(ValueError, "view_index"):
                    detections_from_result(result, view_index, 0.25)

    def test_detector_batches_two_images_once_with_exact_predict_arguments(self):
        results = [FakeResult(None), FakeResult(None)]
        model = FakeModel(results=results)
        detector = YoloObbDetector(
            "ignored.pt", confidence=0.6, imgsz=512, device="mps", model=model
        )
        left = np.zeros((800, 848), dtype=np.uint8)
        right = np.ones((800, 848), dtype=np.uint8)

        detections = detector.detect([left, right])

        self.assertEqual(detections, [[], []])
        self.assertEqual(len(model.predict_calls), 1)
        images, kwargs = model.predict_calls[0]
        self.assertEqual(images, [left, right])
        self.assertEqual(
            kwargs, {"imgsz": 512, "conf": 0.6, "device": "mps", "verbose": False},
        )

    def test_detector_indexes_nonempty_results_by_view(self):
        result = FakeResult(FakeObb([[[0, 0], [4, 0], [4, 4], [0, 4]]], [0], [0.9]))
        detector = YoloObbDetector("ignored.pt", model=FakeModel(results=[result, result]))

        detections = detector.detect([np.zeros((2, 2)), np.zeros((2, 2))])

        self.assertEqual([view[0].view_index for view in detections], [0, 1])

    def test_detector_requires_exactly_two_inputs_and_results(self):
        detector = YoloObbDetector("ignored.pt", model=FakeModel(results=[FakeResult(None)]))
        image = np.zeros((2, 2), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, r"exactly 2 images"):
            detector.detect([image])
        with self.assertRaisesRegex(ValueError, r"exactly 2 results"):
            detector.detect([image, image])

    def test_constructor_validates_confidence_and_imgsz(self):
        model = FakeModel()
        for confidence in (-0.01, 1.01, np.nan, np.inf, "bad", True):
            with self.subTest(confidence=confidence):
                with self.assertRaisesRegex(ValueError, "confidence"):
                    YoloObbDetector("ignored.pt", confidence=confidence, model=model)
        for imgsz in (0, -1, 1.5, np.nan, np.inf, "bad", True):
            with self.subTest(imgsz=imgsz):
                with self.assertRaisesRegex(ValueError, "imgsz"):
                    YoloObbDetector("ignored.pt", imgsz=imgsz, model=model)

    def test_constructor_accepts_numeric_boundaries_and_stores_normalized_settings(self):
        detector = YoloObbDetector(Path("model.pt"), confidence=1, imgsz=np.int64(640), device=7, model=FakeModel())
        self.assertEqual(detector.confidence, 1.0)
        self.assertEqual(detector.imgsz, 640)
        self.assertEqual(detector.device, "7")
        self.assertEqual(detector.model_path, "model.pt")

    def test_injected_model_does_not_import_ultralytics(self):
        with patch.dict(sys.modules, {"ultralytics": None}):
            detector = YoloObbDetector("ignored.pt", model=FakeModel())
        self.assertIsInstance(detector.model, FakeModel)

    def test_noninjected_model_lazily_loads_yolo_from_ultralytics(self):
        calls = []

        def fake_yolo(path):
            calls.append(path)
            return FakeModel()

        module = types.ModuleType("ultralytics")
        module.YOLO = fake_yolo
        with patch.dict(sys.modules, {"ultralytics": module}):
            detector = YoloObbDetector("loaded.pt")
        self.assertEqual(calls, ["loaded.pt"])
        self.assertIsInstance(detector.model, FakeModel)


if __name__ == "__main__":
    unittest.main()
