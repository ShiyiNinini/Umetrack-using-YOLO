import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


def exporter_module():
    path = Path(__file__).parents[1] / "tools" / "export_t265_calibration.py"
    spec = importlib.util.spec_from_file_location("export_t265_calibration", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make_calibration():
    def camera(x):
        return SimpleNamespace(
            width=848, height=800, f=(287.0, 287.5), c=(424.0, 400.0),
            coeffs=(-0.01, 0.05, -0.049, 0.01),
            camera_to_world_xf=np.array(
                [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
            ),
        )
    return SimpleNamespace(cameras=[camera(0.0), camera(0.064)], camera_angles=[0.0, 0.0])


class FakeCapture:
    instances = []

    def __init__(self, **kwargs):
        self.calibration = make_calibration()
        self.closed = False
        self.__class__.instances.append(self)

    def close(self):
        self.closed = True


class ExportCalibrationTests(unittest.TestCase):
    def setUp(self):
        FakeCapture.instances.clear()

    def test_exports_replay_compatible_two_view_calibration(self):
        exporter = exporter_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "calibration.json"
            with patch.object(exporter, "RealSenseStereoCapture", FakeCapture):
                self.assertEqual(exporter.export_calibration(destination), destination)
            payload = json.loads(destination.read_text())
        self.assertEqual(set(payload), {"camera_angles", "cameras"})
        self.assertEqual(len(payload["cameras"]), 2)
        self.assertTrue(all(c["width"] == 848 and c["height"] == 800 for c in payload["cameras"]))
        self.assertTrue(FakeCapture.instances[-1].closed)

    def test_existing_destination_refused_without_force(self):
        exporter = exporter_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "calibration.json"
            destination.write_text("original")
            with patch.object(exporter, "RealSenseStereoCapture", FakeCapture):
                with self.assertRaises(FileExistsError):
                    exporter.export_calibration(destination)
            self.assertEqual(destination.read_text(), "original")
        self.assertFalse(FakeCapture.instances)

    def test_force_overwrites_existing_destination(self):
        exporter = exporter_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "calibration.json"
            destination.write_text("original")
            with patch.object(exporter, "RealSenseStereoCapture", FakeCapture):
                exporter.export_calibration(destination, force=True)
            self.assertEqual(json.loads(destination.read_text())["cameras"][0]["model"], "pinhole")

    def test_malformed_calibrations_are_rejected_and_capture_closed(self):
        cases = [
            (lambda c: setattr(c, "cameras", [c.cameras[0]]), "exactly two cameras"),
            (lambda c: setattr(c.cameras[0], "f", (np.nan, 287.5)), "intrinsics"),
            (lambda c: setattr(c.cameras[1], "camera_to_world_xf", np.zeros((3, 3))), "extrinsics"),
            (lambda c: c.cameras[1].camera_to_world_xf.__setitem__((0, 0), -1), "extrinsics"),
            (lambda c: setattr(c.cameras[0], "width", 640), "image size"),
        ]
        for mutator, message in cases:
            exporter = exporter_module()
            class MalformedCapture(FakeCapture):
                def __init__(self, **kwargs):
                    super().__init__(**kwargs)
                    mutator(self.calibration)
            with tempfile.TemporaryDirectory() as temp_dir:
                with patch.object(exporter, "RealSenseStereoCapture", MalformedCapture):
                    with self.assertRaisesRegex(ValueError, message):
                        exporter.export_calibration(Path(temp_dir) / "calibration.json")
            self.assertTrue(MalformedCapture.instances[-1].closed)

    def test_capture_closed_when_serialization_fails(self):
        exporter = exporter_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(exporter, "RealSenseStereoCapture", FakeCapture), patch.object(
                exporter, "calibration_to_jsonable", side_effect=RuntimeError("boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    exporter.export_calibration(Path(temp_dir) / "calibration.json")
        self.assertTrue(FakeCapture.instances[-1].closed)


if __name__ == "__main__":
    unittest.main()
