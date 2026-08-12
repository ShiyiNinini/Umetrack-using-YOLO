import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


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
            width=848,
            height=800,
            f=(287.0, 287.5),
            c=(424.0, 400.0),
            coeffs=(-0.01, 0.05, -0.049, 0.01),
            camera_to_world_xf=np.array(
                [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                dtype=float,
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


def test_exports_replay_compatible_two_view_calibration(tmp_path):
    exporter = exporter_module()

    destination = tmp_path / "calibration.json"
    with patch.object(exporter, "RealSenseStereoCapture", FakeCapture):
        assert exporter.export_calibration(destination) == destination

    payload = json.loads(destination.read_text())
    assert set(payload) == {"camera_angles", "cameras"}
    assert len(payload["cameras"]) == 2
    assert all(camera["width"] == 848 and camera["height"] == 800 for camera in payload["cameras"])
    assert FakeCapture.instances[-1].closed


def test_existing_destination_refused_without_force(tmp_path):
    exporter = exporter_module()

    destination = tmp_path / "calibration.json"
    destination.write_text("original")
    FakeCapture.instances.clear()
    with patch.object(exporter, "RealSenseStereoCapture", FakeCapture):
        with pytest.raises(FileExistsError):
            exporter.export_calibration(destination)
    assert not FakeCapture.instances
    assert destination.read_text() == "original"


def test_force_overwrites_existing_destination(tmp_path):
    exporter = exporter_module()

    destination = tmp_path / "calibration.json"
    destination.write_text("original")
    with patch.object(exporter, "RealSenseStereoCapture", FakeCapture):
        exporter.export_calibration(destination, force=True)
    assert json.loads(destination.read_text())["cameras"][0]["model"] == "pinhole"


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda c: setattr(c, "cameras", [c.cameras[0]]), "exactly two cameras"),
        (lambda c: setattr(c.cameras[0], "f", (np.nan, 287.5)), "intrinsics"),
        (lambda c: setattr(c.cameras[1], "camera_to_world_xf", np.zeros((3, 3))), "extrinsics"),
        (lambda c: setattr(c.cameras[0], "width", 640), "image size"),
    ],
)
def test_malformed_calibration_is_rejected_and_capture_closed(tmp_path, mutator, message):
    exporter = exporter_module()

    class MalformedCapture(FakeCapture):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            mutator(self.calibration)

    with patch.object(exporter, "RealSenseStereoCapture", MalformedCapture):
        with pytest.raises(ValueError, match=message):
            exporter.export_calibration(tmp_path / "calibration.json")
    assert MalformedCapture.instances[-1].closed


def test_capture_closed_when_serialization_fails(tmp_path):
    exporter = exporter_module()

    with patch.object(exporter, "RealSenseStereoCapture", FakeCapture), patch.object(
        exporter, "calibration_to_jsonable", side_effect=RuntimeError("boom")
    ):
        with pytest.raises(RuntimeError, match="boom"):
            exporter.export_calibration(tmp_path / "calibration.json")
    assert FakeCapture.instances[-1].closed
