import unittest

import numpy as np

from lib.realtime.yolo_obb import (
    EXPECTED_NAMES,
    YoloObbDetector,
    detections_from_result,
    validate_obb_model,
)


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

    def test_rejects_wrong_model_task_and_class_mapping(self):
        with self.assertRaisesRegex(ValueError, r"task.*detect"):
            validate_obb_model(FakeModel(task="detect"))
        with self.assertRaisesRegex(ValueError, r"names.*hand"):
            validate_obb_model(FakeModel(names={0: "hand"}))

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

    def test_detector_requires_exactly_two_inputs_and_results(self):
        detector = YoloObbDetector("ignored.pt", model=FakeModel(results=[FakeResult(None)]))
        image = np.zeros((2, 2), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, r"exactly 2 images"):
            detector.detect([image])
        with self.assertRaisesRegex(ValueError, r"exactly 2 results"):
            detector.detect([image, image])

    def test_constructor_validates_confidence_and_imgsz(self):
        model = FakeModel()
        for confidence in (-0.01, 1.01):
            with self.subTest(confidence=confidence):
                with self.assertRaisesRegex(ValueError, "confidence"):
                    YoloObbDetector("ignored.pt", confidence=confidence, model=model)
        for imgsz in (0, -1):
            with self.subTest(imgsz=imgsz):
                with self.assertRaisesRegex(ValueError, "imgsz"):
                    YoloObbDetector("ignored.pt", imgsz=imgsz, model=model)


if __name__ == "__main__":
    unittest.main()
