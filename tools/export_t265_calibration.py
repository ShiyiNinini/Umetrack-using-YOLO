#!/usr/bin/env python3
"""Export native Intel RealSense T265 factory calibration for offline replay.

The exporter captures no image data. It starts the infrared fisheye streams so
librealsense exposes the factory intrinsics/extrinsics, then writes the complete
two-view JSON consumed by ``run_yolo_obb_umetrack_replay.py``.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Callable, Optional, Union

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.realtime.calibration import calibration_to_jsonable
from lib.realtime.capture import RealSenseStereoCapture


def _validate_calibration(calibration, width: int, height: int) -> None:
    cameras = getattr(calibration, "cameras", None)
    if not isinstance(cameras, (list, tuple)) or len(cameras) != 2:
        raise ValueError("calibration must contain exactly two cameras")
    angles = getattr(calibration, "camera_angles", None)
    if not isinstance(angles, (list, tuple)) or len(angles) != 2:
        raise ValueError("calibration camera_angles must contain exactly two values")
    if not all(math.isfinite(float(value)) for value in angles):
        raise ValueError("calibration camera_angles must be finite")
    for index, camera in enumerate(cameras):
        if int(getattr(camera, "width", -1)) != width or int(getattr(camera, "height", -1)) != height:
            raise ValueError(f"calibration image size for camera {index} must be {width}x{height}")
        try:
            intrinsics = [*camera.f, *camera.c]
        except (AttributeError, TypeError):
            raise ValueError(f"calibration intrinsics for camera {index} are malformed") from None
        if len(intrinsics) != 4 or not all(math.isfinite(float(value)) for value in intrinsics):
            raise ValueError(f"calibration intrinsics for camera {index} are malformed")
        if any(float(value) <= 0 for value in camera.f):
            raise ValueError(f"calibration intrinsics for camera {index} must have positive focal lengths")
        distortion = getattr(camera, "coeffs", None)
        try:
            distortion_values = list(distortion) if distortion is not None else []
        except TypeError:
            distortion_values = []
        if len(distortion_values) != 4 or not all(math.isfinite(float(value)) for value in distortion_values):
            raise ValueError(f"calibration intrinsics distortion for camera {index} is malformed")
        try:
            xf = np.asarray(camera.camera_to_world_xf, dtype=float)
        except (AttributeError, TypeError, ValueError):
            raise ValueError(f"calibration extrinsics for camera {index} are malformed") from None
        if xf.shape != (4, 4) or not np.all(np.isfinite(xf)):
            raise ValueError(f"calibration extrinsics for camera {index} are malformed")
        if not np.allclose(xf[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
            raise ValueError(f"calibration extrinsics for camera {index} must be homogeneous")
        rotation = xf[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3):
            raise ValueError(f"calibration extrinsics for camera {index} have invalid rotation")
        if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-3):
            raise ValueError(f"calibration extrinsics for camera {index} have invalid rotation")


def export_calibration(
    destination: Union[str, os.PathLike],
    *,
    force: bool = False,
    capture_factory: Optional[Callable[..., object]] = None,
    width: int = 848,
    height: int = 800,
    fps: int = 30,
) -> Path:
    """Export calibration atomically and return the destination path."""
    path = Path(destination)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing calibration: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"output path is not a regular file: {path}")
    if not path.parent.exists():
        raise FileNotFoundError(f"output directory does not exist: {path.parent}")
    if width != 848 or height != 800:
        raise ValueError("T265 calibration export requires native 848x800 fisheye images")

    if capture_factory is None:
        capture_factory = RealSenseStereoCapture
    capture = None
    temporary = None
    try:
        capture = capture_factory(stream="infrared", width=width, height=height, fps=fps)
        calibration = getattr(capture, "calibration", None)
        if calibration is None:
            raise ValueError("RealSense capture did not provide infrared calibration")
        _validate_calibration(calibration, width, height)
        payload = calibration_to_jsonable(calibration)
        # Ensure the JSON is immediately loadable by the replay loader.
        if not isinstance(payload, dict) or len(payload.get("cameras", [])) != 2:
            raise ValueError("serialized calibration must contain exactly two cameras")
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        return path
    finally:
        if capture is not None:
            capture.close()
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="calibration JSON destination")
    parser.add_argument("--force", action="store_true", help="replace an existing destination")
    parser.add_argument("--fps", type=int, default=30)
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    export_calibration(args.output, force=args.force, fps=args.fps)
    print(f"Exported native 848x800 T265 calibration to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
