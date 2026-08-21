import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import lib.realtime.geometry as stereo_geometry
import lib.realtime.obb_crop as obb_crop
from lib.realtime.yolo_state import (
    HandLifecycle, PoseHealthMeasurement, WatchdogMeasurement, YoloTrackingCoordinator, axis_aligned_bbox,
    bbox_iou, evaluate_watchdog, normalized_center_distance,
    evaluate_pose_health, projection_outside_ratio, wrist_jump,
)
from lib.realtime.yolo_obb import (
    EXPECTED_NAMES,
    ObbDetection,
    YoloObbDetector,
    detections_from_result,
    validate_obb_model,
)
from lib.common.camera import PinholePlaneCameraModel
from lib.realtime.calibration import FactoryIntrinsics, KannalaBrandt4CameraModel
from lib.realtime.obb_crop import crop_camera_from_obb, sample_obb_boundary
from lib.realtime.overlay import draw_obb, render_yolo_detections
from lib.realtime.yolo_diagnostics import HandDiagnostics, FrameDiagnostics, dumps_frame_record
from lib.tracker.tracker import InputFrame, ViewData
from lib.tracker.tracking_result import SingleHandPose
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
    def test_render_yolo_detections_accepts_detector_two_view_sequence(self):
        views = [np.zeros((40, 40, 3), dtype=np.uint8) for _ in range(2)]
        detection = ObbDetection(0, 0, 0, 0.9, np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=float))
        rendered = render_yolo_detections(views, [[detection], []], detection_frame=True)
        self.assertGreater(int(rendered[0].sum()), 0)
        self.assertEqual(int(rendered[1].sum()), 0)

    def test_render_yolo_detections_rejects_malformed_view_container_or_detection(self):
        views = [np.zeros((40, 40, 3), dtype=np.uint8) for _ in range(2)]
        with self.assertRaises(ValueError): render_yolo_detections(views, [[[]]], detection_frame=True)
        with self.assertRaises(ValueError): render_yolo_detections(views, {2: []}, detection_frame=True)
        with self.assertRaises(ValueError): render_yolo_detections(views, [[{"corners": [[1, 1]], "confidence": 0.9}], []], detection_frame=True)

    def test_associated_overlay_uses_owner_style_not_raw_hint(self):
        views = [np.zeros((40, 40, 3), dtype=np.uint8) for _ in range(2)]
        d0 = ObbDetection(0, 0, 0, 0.9, np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=float))
        d1 = ObbDetection(1, 0, 0, 0.9, np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=float))
        rendered = render_yolo_detections(views, [[d0], [d1]], detection_frame=True,
                                          associations={1: {0: d0, 1: d1}})
        self.assertGreater(int(rendered[0][:, :, 0].sum()), 0)
        self.assertGreater(int(rendered[0][:, :, 2].sum()), 0)
        self.assertEqual(int(rendered[0][:, :, 1].sum()), 0)

    def test_empty_associations_suppresses_raw_overlay(self):
        views = [np.zeros((40, 40, 3), dtype=np.uint8) for _ in range(2)]
        d = ObbDetection(0, 0, 0, 0.9, np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=float))
        rendered = render_yolo_detections(views, [[d], []], detection_frame=True, associations={})
        self.assertEqual(int(sum(v.sum() for v in rendered)), 0)

    def test_associations_strict_contract_and_inputs_immutable(self):
        views = [np.zeros((40, 40, 3), dtype=np.uint8) for _ in range(2)]
        d0 = ObbDetection(0, 0, 0, 0.9, np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=float))
        d1 = ObbDetection(1, 0, 0, 0.9, np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=float))
        associations = {0: {0: d0, 1: d1}}
        before = (dict(associations), d0.corners.copy(), views[0].copy())
        for bad in ({True: {0: d0, 1: d1}}, {0: {0: d0}}, {0: {0: object(), 1: d1}}, {0: {0: d1, 1: d1}}):
            with self.assertRaises(ValueError): render_yolo_detections(views, [[], []], detection_frame=True, associations=bad)
        with self.assertRaises(ValueError): render_yolo_detections(views, [[], []], detection_frame=True, associations={0.0: {0: d0, 1: d1}})
        self.assertEqual(associations, before[0]); np.testing.assert_array_equal(d0.corners, before[1]); np.testing.assert_array_equal(views[0], before[2])

    def test_draw_obb_rotated_polygon_is_immutable_and_validates_inputs(self):
        image = np.zeros((100, 100), dtype=np.uint8)
        corners = np.array([[10, 30], [40, 10], [70, 40], [40, 60]], dtype=float)
        rendered = draw_obb(image, corners, (0, 255, 0), "L/0")
        self.assertEqual(rendered.shape, (100, 100, 3))
        self.assertEqual(int(image.sum()), 0)
        self.assertGreater(int(rendered.sum()), 0)
        with self.assertRaises(ValueError): draw_obb(image, corners[:3], (0, 255, 0), "x")
        with self.assertRaises(ValueError): draw_obb(image, np.full((4, 2), np.nan), (0, 255, 0), "x")
        with self.assertRaises(ValueError): draw_obb(image, corners, (0, 1), "x")

    def test_yolo_frame_diagnostics_has_stable_two_hand_json_schema(self):
        record = FrameDiagnostics(3, timestamp=1.5, timestamp_delta_ms=20.0, yolo_ran=True,
                                  timings={"yolo_ms": np.float64(2.0)},
                                  hands={0: HandDiagnostics(state="tracking", roi_source="yolo",
                                      landmarks_3d=np.zeros((21, 3)), valid=True, reason="ok")})
        payload = record.to_jsonable()
        self.assertEqual(set(payload["hands"]), {"0", "1"})
        self.assertEqual(payload["schema_version"], 1)
        self.assertIn("raw", payload["hands"]["0"])
        self.assertEqual(payload["hands"]["0"]["decision"]["valid"], True)
        self.assertIsNone(payload["hands"]["1"]["landmarks_3d"])
        self.assertIsNot(payload["hands"]["0"]["raw"], record.hands[0].raw_observations)
        dumps_frame_record(record)

    def test_raw_observations_reject_reserved_canonical_collisions(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            HandDiagnostics(raw_observations={"iou": 0.2}).to_jsonable()

    def test_diagnostics_reject_unsupported_values_and_extra_hand_ids_at_boundary(self):
        with self.assertRaises(TypeError):
            HandDiagnostics(raw_observations={"object": object()})
        with self.assertRaises(ValueError):
            FrameDiagnostics(0, hands={2: HandDiagnostics()})
        with self.assertRaises(TypeError):
            FrameDiagnostics(0, timestamp=object())
    def test_watchdog_measurement_deep_copies_nested_json_and_validates_contract(self):
        per_view = {0: 0.5}
        measurement = WatchdogMeasurement(1, 0.5, 0.1, 2, 0.0, True, "ok", per_view, {0: 0.0})
        per_view[0] = 0.0
        payload = measurement.to_jsonable()
        payload["measurements"]["per_view_iou"][0] = 0.0
        self.assertEqual(measurement.per_view_iou[0], 0.5)
        self.assertIsNot(payload["raw"], payload["measurements"])
        for kwargs in (
            {"matching_views": True}, {"matching_views": 3},
            {"min_projected_iou": 1.1}, {"outside_ratio": -0.1},
            {"valid": True, "reason": "bad"}, {"valid": False, "reason": "ok"},
        ):
            values = dict(matching_views=0, min_projected_iou=None, normalized_center_distance=None,
                          wrist_jump_mm=None, outside_ratio=None, valid=False, reason="bad")
            values.update(kwargs)
            with self.assertRaises(ValueError): WatchdogMeasurement(**values)

    def test_watchdog_rejects_strict_visibility_ids_and_thresholds(self):
        points = np.array([[0., 0.], [1., 0.], [1., 1.]])
        with self.assertRaises(ValueError): projection_outside_ratio(points, (2, 2), [True, 0, True])
        with self.assertRaises(ValueError): YoloTrackingCoordinator().should_detect(0, [False])
        with self.assertRaises(ValueError): YoloTrackingCoordinator().should_detect(0, [0.0])
        with self.assertRaises(ValueError): YoloTrackingCoordinator().should_detect(0, ["0"])
        p = {0: points, 1: points}; o = {0: (0, 0, 1, 1), 1: (0, 0, 1, 1)}
        with self.assertRaises(ValueError): evaluate_watchdog(p, o, iou_threshold=np.nan)
        with self.assertRaises(ValueError): evaluate_watchdog(p, {0: o[0], 2: o[1]})
        with self.assertRaisesRegex(ValueError, "missing"):
            evaluate_watchdog(p, o, image_size={0: (2, 2)})

    def test_watchdog_validates_unmatched_observations_and_lifecycle_resets(self):
        points = np.array([[0., 0.], [1., 0.], [1., 1.]])
        with self.assertRaises(ValueError): evaluate_watchdog({0: points, 1: [[0, 0]]}, {0: (0, 0, 1, 1)})
        c = YoloTrackingCoordinator(max_anomalies=2)
        c.mark_tracked(0); c.observe(0, False, "lost"); c.mark_detecting(0)
        self.assertEqual(c.streaks[0], 0)
        c.observe(0, False, "lost")
        self.assertEqual(c.streaks[0], 1)
        c.mark_recovering(0)
        self.assertEqual(c.streaks[0], 0)
        c.mark_tracked(1); c.mark_recovering(0)
        self.assertFalse(c.should_detect(1, (1,)))

    def test_watchdog_rejects_boolean_per_view_metrics(self):
        with self.assertRaises(ValueError):
            WatchdogMeasurement(1, 0.5, 0.1, None, 0.0, True, "ok", {0: True}, {})

    def test_observe_requires_coherent_reason_and_is_atomic_on_rejection(self):
        c = YoloTrackingCoordinator()
        c.mark_tracked(0)
        before = (dict(c.states), dict(c.streaks), dict(c.latest), dict(c.latest_reasons))
        with self.assertRaises(ValueError): c.observe(0, True, "bad")
        self.assertEqual((c.states, c.streaks, c.latest, c.latest_reasons), before)
        with self.assertRaises(ValueError): c.observe(0, False, "")
        self.assertEqual((c.states, c.streaks, c.latest, c.latest_reasons), before)
        measurement = WatchdogMeasurement(0, None, None, None, None, False, "lost")
        with self.assertRaises(ValueError): c.observe(0, True, "ok", measurement)
        self.assertEqual((c.states, c.streaks, c.latest, c.latest_reasons), before)

    def test_yolo_watchdog_measurement_is_frozen_and_jsonable(self):
        measurement = WatchdogMeasurement(
            matching_views=2,
            min_projected_iou=0.5,
            normalized_center_distance=0.1,
            wrist_jump_mm=2.0,
            outside_ratio=0.0,
            valid=True,
            reason="ok",
        )
        self.assertEqual(measurement.to_jsonable()["decision"]["valid"], True)
        with self.assertRaises((AttributeError, TypeError)):
            measurement.valid = False
        self.assertEqual(HandLifecycle.TRACKING.value, "tracking")

    def test_watchdog_schedule_and_independent_recovery(self):
        c = YoloTrackingCoordinator()
        self.assertTrue(all(c.should_detect(i, ()) for i in range(4)))
        self.assertEqual([i for i in range(31) if c.should_detect(i, (0,))], [0, 10, 20, 30])
        self.assertEqual([i for i in range(61) if c.should_detect(i, (0, 1))], [0, 30, 60])
        c.mark_tracked(0); c.mark_tracked(1)
        self.assertEqual([c.observe(0, False, "lost"), c.observe(0, False, "lost"), c.observe(0, False, "lost")], [set(), set(), {0}])
        self.assertEqual(c.get_state(0), HandLifecycle.RECOVERING)
        self.assertEqual(c.get_state(1), HandLifecycle.TRACKING)
        self.assertFalse(c.should_detect(1, (1,)))
        c.observe(0, True, "ok")
        self.assertEqual(c.get_state(0), HandLifecycle.TRACKING)

    def test_recovery_sibling_does_not_override_one_displayable_hand_cadence(self):
        c = YoloTrackingCoordinator()
        c.mark_tracked(0)
        c.mark_recovering(1)
        self.assertEqual([i for i in range(31) if c.should_detect(i, (0,))], [0, 10, 20, 30])

    def test_two_displayable_hands_with_recovery_use_search_cadence(self):
        c = YoloTrackingCoordinator()
        c.mark_tracked(0)
        c.mark_tracked(1)
        c.mark_recovering(1)
        self.assertEqual([i for i in range(31) if c.should_detect(i, (0, 1))], [0, 10, 20, 30])

    def test_watchdog_pure_metrics_and_boundaries(self):
        points = np.array([[1., 2.], [5., 2.], [5., 6.], [1., 6.]])
        self.assertEqual(axis_aligned_bbox(points), (1., 2., 5., 6.))
        self.assertEqual(bbox_iou((0, 0, 2, 2), (0, 0, 2, 2)), 1.0)
        self.assertEqual(bbox_iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)
        self.assertEqual(bbox_iou((0, 0, 0, 0), (0, 0, 0, 0)), 0.0)
        self.assertAlmostEqual(normalized_center_distance((0, 0, 2, 2), (1, 1, 3, 3)), 0.5)
        self.assertEqual(projection_outside_ratio(np.array([[-1., 1.], [1., 1.]]), (4, 4)), .5)
        self.assertEqual(wrist_jump((0, 0, 0), (3, 4, 0)), 5.0)

    def test_watchdog_evaluation_requires_stereo_and_threshold_priority(self):
        p = {0: np.array([[0., 0.], [10., 0.], [10., 10.], [0., 10.]]),
             1: np.array([[0., 0.], [10., 0.], [10., 10.], [0., 10.]])}
        o = {0: (0, 0, 10, 10), 1: (0, 0, 10, 10)}
        self.assertTrue(evaluate_watchdog(p, o, image_size=(20, 20)).valid)
        self.assertFalse(evaluate_watchdog({0: p[0]}, {0: o[0]}).valid)
        bad = dict(o); bad[0] = (20, 20, 30, 30)
        self.assertEqual(evaluate_watchdog(p, bad).reason, "iou_below_threshold")

    def test_watchdog_rejects_malformed_inputs_and_hand_confidence_is_irrelevant(self):
        with self.assertRaises(ValueError): YoloTrackingCoordinator(search_interval=0)
        c = YoloTrackingCoordinator()
        with self.assertRaises(ValueError): c.should_detect(-1, ())
        with self.assertRaises(ValueError): c.get_state(2)
        with self.assertRaises(ValueError): axis_aligned_bbox([[1, 2, 3]])
        with self.assertRaises(ValueError): bbox_iou((2, 2, 1, 1), (0, 0, 1, 1))
        with self.assertRaises(ValueError): evaluate_watchdog({0: [[0, 0]]}, {0: (0, 0, 1, 1)})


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

    def test_public_ray_helpers_preserve_triangulation_geometry(self):
        self.assertTrue(hasattr(stereo_geometry, "world_ray"))
        self.assertTrue(hasattr(stereo_geometry, "closest_ray_midpoint"))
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
        world = np.array([25.0, -15.0, 500.0])
        pixels = [
            camera.eye_to_window(camera.world_to_eye(world)) for camera in cameras
        ]

        rays = [
            stereo_geometry.world_ray(camera, pixel)
            for camera, pixel in zip(cameras, pixels)
        ]
        midpoint = stereo_geometry.closest_ray_midpoint(*rays[0], *rays[1])
        triangulated = stereo_geometry.triangulate_landmarks(
            cameras, np.array([pixels[0]]), np.array([pixels[1]])
        )

        np.testing.assert_allclose(midpoint, world, atol=1e-8)
        np.testing.assert_allclose(triangulated.points_world[0], midpoint, atol=1e-8)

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


class YoloStereoBootstrapTests(unittest.TestCase):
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
                ViewData(np.zeros((480, 640), np.uint8), cameras[1], 0.1),
            ]
        )
        return cameras, frame

    @staticmethod
    def detection(camera, world, view_index, hand_hint=0, half_size=20.0):
        center = camera.eye_to_window(camera.world_to_eye(np.asarray(world)))
        x, y = center
        corners = np.array(
            [
                [x - half_size, y - half_size],
                [x + half_size, y - half_size],
                [x + half_size, y + half_size],
                [x - half_size, y + half_size],
            ]
        )
        return ObbDetection(view_index, hand_hint, hand_hint, 0.9, corners)

    @staticmethod
    def pose_at(world):
        wrist = np.eye(4, dtype=np.float32)
        wrist[:3, 3] = world
        return SingleHandPose(np.zeros(20, np.float32), wrist, 1.0)

    def stereo_detections(self, cameras, worlds, hints):
        return [
            [
                self.detection(camera, world, view_index, hint)
                for world, hint in zip(worlds, hints)
            ]
            for view_index, camera in enumerate(cameras)
        ]

    def test_pair_geometry_returns_immutable_typed_components_and_keeps_class_soft(self):
        from lib.realtime.yolo_bootstrap import PairGeometry, pair_geometry

        cameras, _ = self.make_stereo()
        world = np.array([25.0, -15.0, 500.0])
        left = self.detection(cameras[0], world, 0, hand_hint=0)
        right = self.detection(cameras[1], world, 1, hand_hint=1)

        measurement = pair_geometry(cameras, left, right)

        self.assertIsInstance(measurement, PairGeometry)
        np.testing.assert_allclose(measurement.world_point, world, atol=1e-7)
        self.assertLess(measurement.reprojection_error_px, 1e-7)
        self.assertLess(measurement.ray_separation_mm, 1e-7)
        self.assertAlmostEqual(measurement.log_diagonal_ratio, 0.0)
        self.assertGreater(measurement.handedness_disagreement_penalty, 0.0)
        self.assertEqual(measurement.score, measurement.cost)
        with self.assertRaises(ValueError):
            measurement.world_point[0] = 999.0

    def test_pair_geometry_direct_contract_is_finite_nonnegative_and_defensive(self):
        from lib.realtime.yolo_bootstrap import PairGeometry

        point = np.array([1.0, 2.0, 3.0])
        geometry = PairGeometry(point, 1, 2, 3, 4, 5, 6)
        self.assertEqual(geometry.world_point.dtype, np.float64)
        self.assertEqual(geometry.cost, 1.0)
        point[0] = 99
        self.assertEqual(geometry.world_point[0], 1.0)
        for field in ("cost", "reprojection_error_px", "ray_separation_mm",
                      "log_diagonal_ratio", "vertical_center_difference",
                      "handedness_disagreement_penalty"):
            for value in (True, np.nan, np.inf, -1.0, "bad"):
                kwargs = dict(world_point=[1, 2, 3], cost=1, reprojection_error_px=1,
                              ray_separation_mm=1, log_diagonal_ratio=1,
                              vertical_center_difference=1,
                              handedness_disagreement_penalty=1)
                kwargs[field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        PairGeometry(**kwargs)

    def test_single_stereo_hand_seeds_without_waiting_for_two(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        detections = self.stereo_detections(cameras, [[40.0, 0.0, 450.0]], [0])

        seeds = YoloStereoBootstrap().seed(frame, detections, {})

        self.assertEqual(set(seeds), {0})
        self.assertEqual(set(seeds[0].crop_cameras), {0, 1})
        self.assertEqual(set(seeds[0].detections), {0, 1})
        self.assertEqual(type(seeds[0].crop_cameras[0]).__name__, "PinholePlaneCameraModel")

    def test_only_hand_one_can_seed(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        detections = self.stereo_detections(cameras, [[-40.0, 0.0, 450.0]], [1])

        seeds = YoloStereoBootstrap().seed(frame, detections, {})

        self.assertEqual(set(seeds), {1})

    def test_new_identity_requires_matching_stereo_hand_hints(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        # A geometrically valid pair with contradictory class-derived hints is
        # not sufficient evidence to initialise either hand identity.
        detections = [
            [self.detection(cameras[0], [0.0, 0.0, 450.0], 0, hand_hint=0)],
            [self.detection(cameras[1], [0.0, 0.0, 450.0], 1, hand_hint=1)],
        ]

        self.assertEqual(YoloStereoBootstrap().seed(frame, detections, {}), {})

    def test_opposite_consistent_hints_cannot_steal_established_identity(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        detections = self.stereo_detections(
            cameras, [[1.0, 0.0, 450.0]], [1]
        )
        previous = {0: self.pose_at([0.0, 0.0, 450.0])}

        seeds = YoloStereoBootstrap().seed(frame, detections, previous)

        self.assertEqual(set(seeds), {1})

    def test_inconsistent_hints_can_retain_established_identity_but_not_create_new(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        detections = [
            [self.detection(cameras[0], [1.0, 0.0, 450.0], 0, hand_hint=0)],
            [self.detection(cameras[1], [1.0, 0.0, 450.0], 1, hand_hint=1)],
        ]
        previous = {0: self.pose_at([0.0, 0.0, 450.0])}

        seeds = YoloStereoBootstrap().seed(frame, detections, previous)

        self.assertEqual(set(seeds), {0})

    def test_two_hands_seed_with_unique_indices(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        worlds = [[-80.0, 0.0, 450.0], [90.0, 0.0, 500.0]]
        detections = self.stereo_detections(cameras, worlds, [1, 0])

        seeds = YoloStereoBootstrap().seed(frame, detections, {})

        self.assertEqual(set(seeds), {0, 1})
        self.assertNotEqual(seeds[0].hand_index, seeds[1].hand_index)

    def test_temporal_wrist_identity_beats_opposite_classes_after_crossing_order(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        worlds = [[75.0, 0.0, 450.0], [-75.0, 0.0, 450.0]]
        detections = [
            [
                self.detection(cameras[0], worlds[0], 0, hand_hint=1),
                self.detection(cameras[0], worlds[1], 0, hand_hint=0),
            ],
            [
                self.detection(cameras[1], worlds[0], 1, hand_hint=0),
                self.detection(cameras[1], worlds[1], 1, hand_hint=1),
            ],
        ]
        detections[1].reverse()
        previous = {
            0: self.pose_at([78.0, 0.0, 450.0]),
            1: self.pose_at([-78.0, 0.0, 450.0]),
        }

        seeds = YoloStereoBootstrap().seed(frame, detections, previous)

        self.assertGreater(seeds[0].detections[0].center[0], 320.0)
        self.assertLess(seeds[1].detections[0].center[0], 320.0)
        self.assertEqual(seeds[0].detections[0].hand_hint, 1)
        self.assertEqual(seeds[1].detections[0].hand_hint, 0)

    def test_new_second_hand_fills_missing_identity_without_changing_prior(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        worlds = [[82.0, 0.0, 450.0], [-90.0, 0.0, 450.0]]
        # Keep the established hand's nearby pair class-compatible, while the
        # second pair provides stereo-consistent evidence for the new hand 1.
        detections = self.stereo_detections(cameras, worlds, [0, 1])
        previous = {0: self.pose_at([80.0, 0.0, 450.0])}

        seeds = YoloStereoBootstrap().seed(frame, detections, previous)

        self.assertEqual(set(seeds), {0, 1})
        self.assertGreater(seeds[0].detections[0].center[0], 320.0)
        self.assertLess(seeds[1].detections[0].center[0], 320.0)

    def test_closest_pair_owns_existing_id_and_nearby_unclaimed_pair_fills_missing_id(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        worlds = [[10.0, 0.0, 450.0], [100.0, 0.0, 450.0]]
        # The near pair has contradictory hints, so temporal continuity retains
        # established hand 0; the far pair has matching hints for new hand 1.
        detections = [
            [
                self.detection(cameras[0], worlds[0], 0, hand_hint=1),
                self.detection(cameras[0], worlds[1], 0, hand_hint=1),
            ],
            [
                self.detection(cameras[1], worlds[0], 1, hand_hint=0),
                self.detection(cameras[1], worlds[1], 1, hand_hint=1),
            ],
        ]
        previous = {0: self.pose_at([0.0, 0.0, 450.0])}

        seeds = YoloStereoBootstrap().seed(frame, detections, previous)

        self.assertEqual(set(seeds), {0, 1})
        self.assertAlmostEqual(seeds[0].detections[0].center[0], 320.0 + 320.0 * 10.0 / 450.0)
        self.assertAlmostEqual(seeds[1].detections[0].center[0], 320.0 + 320.0 * 100.0 / 450.0)

    def test_equidistant_temporal_tie_uses_soft_class_cost_independent_of_input_order(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        worlds = [[-18.0, 0.0, 450.0], [82.0, 0.0, 450.0]]
        previous = {0: self.pose_at([32.0, 0.0, 450.0])}
        forward = self.stereo_detections(cameras, worlds, [1, 0])
        reversed_order = [list(reversed(view)) for view in forward]

        first = YoloStereoBootstrap().seed(frame, forward, previous)
        second = YoloStereoBootstrap().seed(frame, reversed_order, previous)

        self.assertEqual(set(first), {0, 1})
        self.assertEqual(set(second), {0, 1})
        self.assertGreater(first[0].detections[0].center[0], 320.0)
        self.assertGreater(second[0].detections[0].center[0], 320.0)
        self.assertEqual(first[0].detections[0].hand_hint, 0)
        self.assertEqual(second[0].detections[0].hand_hint, 0)

    def test_global_matching_maximizes_pairs_before_cost_in_greedy_trap(self):
        from lib.realtime.yolo_bootstrap import associate_stereo_detections

        cameras, _ = self.make_stereo()
        depth = 450.0
        left_world = [[0.0, 0.0, depth], [0.0, 14.0, depth]]
        right_world = [[0.0, 1.0, depth], [0.0, -12.0, depth]]
        left = [self.detection(cameras[0], p, 0, 0) for p in left_world]
        right = [self.detection(cameras[1], p, 1, 0) for p in right_world]

        pairs = associate_stereo_detections(
            cameras,
            [left, right],
            max_reprojection_error_px=5.0,
            max_vertical_center_difference=0.25,
        )

        self.assertEqual(len(pairs), 2)
        self.assertEqual([(p.left_index, p.right_index) for p in pairs], [(0, 1), (1, 0)])

    def test_invalid_depth_reprojection_parallel_and_size_mismatch_are_filtered(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        valid_world = np.array([0.0, 0.0, 450.0])
        invalid_cases = {}
        for name, world in (("near", [0.0, 0.0, 50.0]), ("far", [0.0, 0.0, 1500.0])):
            invalid_cases[name] = self.stereo_detections(cameras, [world], [0])
        parallel_left = self.detection(cameras[0], valid_world, 0, 0)
        parallel_right = ObbDetection(1, 0, 0, 0.9, parallel_left.corners)
        invalid_cases["parallel"] = [[parallel_left], [parallel_right]]
        left = self.detection(cameras[0], valid_world, 0, 0)
        reprojection = self.detection(cameras[1], valid_world, 1, 0)
        shifted = reprojection.corners + np.array([0.0, 80.0])
        invalid_cases["reprojection"] = [[left], [ObbDetection(1, 0, 0, 0.9, shifted)]]
        invalid_cases["size"] = [
            [self.detection(cameras[0], valid_world, 0, 0, half_size=5.0)],
            [self.detection(cameras[1], valid_world, 1, 0, half_size=80.0)],
        ]

        for name, detections in invalid_cases.items():
            with self.subTest(name=name):
                self.assertEqual(YoloStereoBootstrap().seed(frame, detections, {}), {})

    def test_crop_failure_for_one_pair_does_not_discard_the_other(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        worlds = [[-90.0, 0.0, 450.0], [90.0, 0.0, 450.0]]
        detections = self.stereo_detections(cameras, worlds, [1, 0])
        real_crop = crop_camera_from_obb

        def selective_crop(camera, corners, *args, **kwargs):
            if np.asarray(corners).mean(axis=0)[0] < 300.0:
                raise RuntimeError("isolated synthetic crop failure")
            return real_crop(camera, corners, *args, **kwargs)

        bootstrap = YoloStereoBootstrap()
        with patch("lib.realtime.yolo_bootstrap.crop_camera_from_obb", side_effect=selective_crop):
            seeds = bootstrap.seed(frame, detections, {})

        self.assertEqual(len(seeds), 1)
        self.assertEqual(len(bootstrap.last_failures), 1)

    def test_constructor_and_seed_validate_malformed_contracts(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        for kwargs in (
            {"output_size": [96, 96]},
            {"output_size": (96, True)},
            {"output_size": (0, 96)},
            {"margin": 0},
            {"margin": np.nan},
            {"min_depth_mm": 0},
            {"max_depth_mm": np.inf},
            {"min_depth_mm": 500, "max_depth_mm": 100},
            {"max_reprojection_error_px": 0},
            {"max_ray_separation_mm": np.nan},
            {"max_log_diagonal_ratio": -1},
            {"max_vertical_center_difference": 0},
            {"max_relock_distance_mm": np.inf},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    YoloStereoBootstrap(**kwargs)

        cameras, frame = self.make_stereo()
        detection = self.detection(cameras[0], [0.0, 0.0, 450.0], 0, 0)
        bootstrap = YoloStereoBootstrap()
        malformed = (
            (InputFrame(frame.views[:1]), [[], []]),
            (frame, [[]]),
            (frame, [[], [], []]),
            (frame, [[], [detection]]),
        )
        for bad_frame, bad_detections in malformed:
            with self.subTest(views=len(bad_frame.views), detections=len(bad_detections)):
                with self.assertRaises(ValueError):
                    bootstrap.seed(bad_frame, bad_detections, {})

    def test_seed_dicts_copy_inputs_and_tie_assignment_is_deterministic(self):
        from lib.realtime.yolo_bootstrap import YoloHandSeed, YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        worlds = [[-60.0, 0.0, 450.0], [60.0, 0.0, 450.0]]
        detections = self.stereo_detections(cameras, worlds, [0, 0])
        first = YoloStereoBootstrap().seed(frame, detections, {})
        second = YoloStereoBootstrap().seed(frame, detections, {})

        self.assertEqual(
            [first[index].detections[0].center[0] for index in sorted(first)],
            [second[index].detections[0].center[0] for index in sorted(second)],
        )
        crop_input = dict(first[0].crop_cameras)
        detection_input = dict(first[0].detections)
        copied = YoloHandSeed(0, crop_input, detection_input, 1.0)
        crop_input.clear()
        detection_input.clear()
        self.assertEqual(set(copied.crop_cameras), {0, 1})
        self.assertEqual(set(copied.detections), {0, 1})
        with self.assertRaises(TypeError):
            copied.crop_cameras[0] = first[0].crop_cameras[0]
        with self.assertRaises(TypeError):
            copied.detections[0] = first[0].detections[0]
        for invalid_hand_index in (True, 0.0, -1, 2, "0"):
            with self.subTest(invalid_hand_index=invalid_hand_index):
                with self.assertRaisesRegex(ValueError, "hand_index"):
                    YoloHandSeed(invalid_hand_index, {}, {}, 1.0)

        valid_camera = first[0].crop_cameras
        valid_detection = first[0].detections
        for bad_crops, bad_detections in (
            ({}, valid_detection),
            ({0: valid_camera[0], 1: valid_camera[1], 2: valid_camera[0]}, valid_detection),
            ({0: None, 1: valid_camera[1]}, valid_detection),
            (valid_camera, {}),
            (valid_camera, {0: valid_detection[0], 1: valid_detection[0]}),
        ):
            with self.assertRaises(ValueError):
                YoloHandSeed(0, bad_crops, bad_detections, 1.0)

    def test_previous_pose_keys_and_transforms_are_exact(self):
        from lib.realtime.yolo_bootstrap import _previous_wrist_points
        valid = self.pose_at([0.0, 0.0, 450.0])
        for key in (0.0, True, "0", 2):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    _previous_wrist_points({key: valid})
        for matrix in (np.zeros((3, 3)), np.full((4, 4), np.inf), np.array([[np.nan] * 4] * 4)):
            bad = types.SimpleNamespace(wrist_xform=matrix)
            with self.assertRaises(ValueError):
                _previous_wrist_points({0: bad})

    def test_far_new_hand_uses_missing_identity_instead_of_established_class_match(self):
        from lib.realtime.yolo_bootstrap import YoloStereoBootstrap

        cameras, frame = self.make_stereo()
        detections = self.stereo_detections(cameras, [[-120.0, 0.0, 450.0]], [1])
        previous = {0: self.pose_at([120.0, 0.0, 450.0])}

        seeds = YoloStereoBootstrap().seed(frame, detections, previous)

        self.assertEqual(set(seeds), {1})

    def test_seed_pipeline_merges_existing_and_new_hands_without_mutating_inputs(self):
        from lib.realtime.seed_crop_pipeline import track_frame_with_seed_crops

        cameras, frame = self.make_stereo()
        pose_crops = {0: {0: "pose0-left", 1: "pose0-right"}}
        seed_crops = {1: {0: "seed1-left", 1: "seed1-right"}}

        class Tracker:
            def __init__(self):
                self.gen_calls = []
                self.track_calls = []

            def gen_crop_cameras(self, *args, **kwargs):
                self.gen_calls.append((args, kwargs))
                return {0: dict(pose_crops[0])}

            def track_frame(self, *args):
                self.track_calls.append(args)
                return "tracked"

        tracker = Tracker()
        result = track_frame_with_seed_crops(
            tracker, frame, "hand-model", pose_crops, seed_crops, [0.0, 0.1]
        )
        self.assertEqual(result, "tracked")
        self.assertEqual(len(tracker.gen_calls), 1)
        self.assertEqual(len(tracker.track_calls), 1)
        self.assertEqual(tracker.track_calls[0][2], {
            0: {0: "pose0-left", 1: "pose0-right"},
            1: {0: "seed1-left", 1: "seed1-right"},
        })
        self.assertEqual(seed_crops, {1: {0: "seed1-left", 1: "seed1-right"}})

    def test_recovery_seed_overrides_only_same_established_hand(self):
        from lib.realtime.seed_crop_pipeline import track_frame_with_seed_crops

        _, frame = self.make_stereo()
        existing = {0: {0: "pose0", 1: "pose0b"}, 1: {0: "pose1", 1: "pose1b"}}
        seeds = {0: {0: "recover0", 1: "recover0b"}}

        class Tracker:
            def gen_crop_cameras(self, *args, **kwargs):
                return {hand: dict(crops) for hand, crops in existing.items()}

            def track_frame(self, *args):
                return args[2]

        combined = track_frame_with_seed_crops(
            Tracker(), frame, "model", {}, seeds, [0.0, 0.1]
        )
        self.assertEqual(combined[0], seeds[0])
        self.assertEqual(combined[1], existing[1])

    def test_seed_pipeline_rejects_insufficient_or_malformed_seed_maps(self):
        from lib.realtime.seed_crop_pipeline import track_frame_with_seed_crops

        _, frame = self.make_stereo()

        class Tracker:
            def gen_crop_cameras(self, *args, **kwargs):
                return {}

            def track_frame(self, *args):
                return None

        bad_maps = ({0: {0: "only-one"}}, {0: {0: "a", 2: "bad"}}, {2: {0: "a", 1: "b"}})
        for bad in bad_maps:
            with self.subTest(seed_crops=bad):
                with self.assertRaises(ValueError):
                    track_frame_with_seed_crops(
                        Tracker(), frame, "model", {}, bad, [0.0, 0.1]
                    )

    def test_seed_pipeline_no_seed_and_calibration_paths_call_once_and_propagate(self):
        from lib.realtime.seed_crop_pipeline import track_frame_with_seed_crops

        _, frame = self.make_stereo()

        class Tracker:
            def __init__(self):
                self.gen_count = 0
                self.track_count = 0
                self.cal_count = 0

            def gen_crop_cameras(self, *args, **kwargs):
                self.gen_count += 1
                return {}

            def track_frame(self, *args):
                self.track_count += 1
                raise RuntimeError("track failed")

            def track_frame_and_calibrate_scale(self, *args):
                self.cal_count += 1
                return "calibrated"

        tracker = Tracker()
        with self.assertRaisesRegex(RuntimeError, "track failed"):
            track_frame_with_seed_crops(
                tracker, frame, "model", {}, None, [0.0, 0.1]
            )
        self.assertEqual((tracker.gen_count, tracker.track_count), (1, 1))
        self.assertEqual(
            track_frame_with_seed_crops(
                tracker, frame, "model", {}, None, [0.0, 0.1], calibrate_scale=True
            ),
            "calibrated",
        )
        self.assertEqual(tracker.cal_count, 1)

class PoseHealthTests(unittest.TestCase):
    def _points(self, outside=False):
        if outside:
            return np.array([[-1., 1.], [-1., 2.], [-1., 3.], [1., 2.]])
        return np.array([[1., 1.], [2., 1.], [2., 2.], [1., 2.]])

    def test_healthy_measurement_is_immutable_and_strictly_jsonable(self):
        ratios = {0: 0.25, 1: 0.5}
        measurement = PoseHealthMeasurement(True, "ok", 0.5, 3, ratios)
        ratios[0] = 1.0
        self.assertEqual(measurement.per_view_outside_ratio[0], 0.25)
        self.assertEqual(measurement.to_jsonable(), {"valid": True, "reason": "ok", "maximum_outside_ratio": 0.5, "wrist_jump_mm": 3.0, "per_view_outside_ratio": {0: 0.25, 1: 0.5}})
        payload = measurement.to_jsonable()
        payload["per_view_outside_ratio"][0] = 0.0
        self.assertEqual(measurement.per_view_outside_ratio[0], 0.25)
        with self.assertRaises((AttributeError, TypeError)):
            measurement.valid = False

    def test_evaluator_flags_either_view_above_half_and_boundary_is_healthy(self):
        healthy = evaluate_pose_health({0: self._points(), 1: self._points()}, image_size={0: (4, 4), 1: (4, 4)})
        self.assertTrue(healthy.valid)
        boundary = evaluate_pose_health({0: np.array([[-1., 1.], [1., 1.]]), 1: self._points()}, image_size={0: (4, 4), 1: (4, 4)})
        self.assertTrue(boundary.valid)
        for view in (0, 1):
            points = {0: self._points(), 1: self._points()}
            points[view] = self._points(outside=True)
            self.assertEqual(evaluate_pose_health(points, image_size={0: (4, 4), 1: (4, 4)}).reason, "outside_ratio_above_threshold")

    def test_wrist_jump_boundary_and_priority(self):
        points = {0: self._points(), 1: self._points()}
        sizes = {0: (4, 4), 1: (4, 4)}
        self.assertTrue(evaluate_pose_health(points, image_size=sizes, previous_wrist_mm=(0, 0, 0), current_wrist_mm=(150, 0, 0)).valid)
        self.assertEqual(evaluate_pose_health(points, image_size=sizes, previous_wrist_mm=(0, 0, 0), current_wrist_mm=(151, 0, 0)).reason, "wrist_jump_above_threshold")

    def test_pose_health_rejects_malformed_nonfinite_and_non_strict_inputs(self):
        points = {0: self._points(), 1: self._points()}
        sizes = {0: (4, 4), 1: (4, 4)}
        for bad_points in ({0: points[0]}, {True: points[0], 1: points[1]}, {0.0: points[0], 1: points[1]}, {0: np.array([[np.nan, 1.]]), 1: points[1]}, {0: {"bad": points[0]}, 1: points[1]}):
            with self.assertRaises(ValueError): evaluate_pose_health(bad_points, image_size=sizes)
        for bad_sizes in ({0: (4, 4)}, {0: (4, 4), 1: (0, 4)}, {0: (4, 4), 1: (np.inf, 4)}, {True: (4, 4), 1: (4, 4)}):
            with self.assertRaises(ValueError): evaluate_pose_health(points, image_size=bad_sizes)
        for kwargs in ({"outside_ratio_threshold": True}, {"outside_ratio_threshold": np.nan}, {"outside_ratio_threshold": 1.1}, {"wrist_jump_threshold_mm": -1}, {"previous_wrist_mm": (0, 0, 0)}, {"current_wrist_mm": (0, 0, 0)}):
            with self.assertRaises(ValueError): evaluate_pose_health(points, image_size=sizes, **kwargs)
        for kwargs in ({"valid": True, "reason": "bad"}, {"valid": False, "reason": ""}, {"valid": False, "reason": "ok"}, {"maximum_outside_ratio": 0.4}, {"per_view_outside_ratio": {0: 0.0, 1: 0.0, 2: 0.0}}, {"per_view_outside_ratio": {0: True, 1: 0.0}}):
            values = dict(valid=False, reason="bad", maximum_outside_ratio=0.0, wrist_jump_mm=None, per_view_outside_ratio={0: 0.0, 1: 0.0})
            values.update(kwargs)
            with self.assertRaises(ValueError): PoseHealthMeasurement(**values)

    def test_pose_health_does_not_change_stable_two_hand_coordinator_cadence(self):
        c = YoloTrackingCoordinator()
        c.mark_tracked(0); c.mark_tracked(1)
        self.assertEqual([i for i in range(61) if c.should_detect(i, (0, 1))], [0, 30, 60])

if __name__ == "__main__":
    unittest.main()
