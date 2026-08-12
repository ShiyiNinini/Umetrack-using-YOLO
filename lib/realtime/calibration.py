"""RealSense fisheye projection and factory-calibration conversion."""

from dataclasses import dataclass
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.common.camera import (
    CameraModel,
    Fisheye62CameraModel,
    NoDistortion,
    PinholePlaneCameraModel,
)


@dataclass(frozen=True)
class FactoryIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    coeffs: Tuple[float, float, float, float]
    model: str


@dataclass(frozen=True)
class FactoryExtrinsics:
    """Transform from the left camera coordinates to right camera coordinates."""

    rotation: np.ndarray
    translation_m: np.ndarray


@dataclass(frozen=True)
class RealSenseStereoCalibration:
    cameras: List[CameraModel]
    camera_angles: List[float]
    baseline_mm: float
    device_name: str = ""
    serial: str = ""


class KannalaBrandt4CameraModel(CameraModel):
    """RealSense KANNALA_BRANDT4 camera model.

    The normalized window coordinate is the distorted ray angle. This keeps the
    model compatible with UmeTrack's CameraModel interface while preserving the
    projection used by the T265 factory calibration.
    """

    distortion_model = NoDistortion

    def __init__(
        self,
        width: int,
        height: int,
        f: Sequence[float],
        c: Sequence[float],
        coeffs: Sequence[float],
        camera_to_world_xf: Optional[np.ndarray] = None,
    ) -> None:
        if len(coeffs) != 4:
            raise ValueError("KANNALA_BRANDT4 requires four distortion coefficients")
        self.coeffs = tuple(float(value) for value in coeffs)
        super().__init__(width, height, f, c, [], camera_to_world_xf)

    @classmethod
    def from_factory(
        cls,
        intrinsics: FactoryIntrinsics,
        camera_to_world_xf: Optional[np.ndarray] = None,
    ) -> "KannalaBrandt4CameraModel":
        _require_kannala_brandt4(intrinsics)
        return cls(
            intrinsics.width,
            intrinsics.height,
            (intrinsics.fx, intrinsics.fy),
            (intrinsics.cx, intrinsics.cy),
            intrinsics.coeffs,
            camera_to_world_xf,
        )

    def project(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.shape[-1] != 3:
            raise ValueError("Expected points with xyz in the final dimension")
        x, y, z = np.moveaxis(vectors, -1, 0)
        radius = np.hypot(x, y)
        theta = np.arctan2(radius, z)
        theta2 = theta * theta
        k1, k2, k3, k4 = self.coeffs
        distorted_theta = theta * (
            1.0
            + theta2
            * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4)))
        )
        scale = np.divide(
            distorted_theta,
            radius,
            out=np.ones_like(distorted_theta),
            where=radius > 1e-12,
        )
        return np.stack((x * scale, y * scale), axis=-1)

    def unproject(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if points.shape[-1] != 2:
            raise ValueError("Expected points with uv in the final dimension")
        distorted_theta = np.linalg.norm(points, axis=-1)
        theta = distorted_theta.copy()
        k1, k2, k3, k4 = self.coeffs
        for _ in range(10):
            theta2 = theta * theta
            polynomial = 1.0 + theta2 * (
                k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4))
            )
            derivative = 1.0 + theta2 * (
                3.0 * k1
                + theta2 * (5.0 * k2 + theta2 * (7.0 * k3 + theta2 * 9.0 * k4))
            )
            residual = theta * polynomial - distorted_theta
            theta -= np.divide(
                residual,
                derivative,
                out=np.zeros_like(residual),
                where=np.abs(derivative) > 1e-12,
            )
        radial_scale = np.divide(
            np.sin(theta),
            distorted_theta,
            out=np.ones_like(theta),
            where=distorted_theta > 1e-12,
        )
        xy = points * radial_scale[..., None]
        return np.concatenate((xy, np.cos(theta)[..., None]), axis=-1)


def _as_xf(matrix: Sequence[Sequence[float]]) -> np.ndarray:
    xf = np.asarray(matrix, dtype=np.float32)
    if xf.shape == (3, 4):
        xf4 = np.eye(4, dtype=np.float32)
        xf4[:3, :] = xf
        return xf4
    if xf.shape == (4, 4):
        return xf
    raise ValueError("camera_to_world_xf must be a 3x4 or 4x4 matrix")


def _camera_from_config(config: Dict) -> CameraModel:
    model = config.get("model", "pinhole").lower()
    width = int(config["width"])
    height = int(config["height"])
    f = (float(config["fx"]), float(config["fy"]))
    c = (float(config["cx"]), float(config["cy"]))
    camera_to_world_xf = _as_xf(config.get("camera_to_world_xf", np.eye(4)))
    if model in {"pinhole", "pinholeplane"}:
        return PinholePlaneCameraModel(
            width, height, f, c, [], camera_to_world_xf=camera_to_world_xf
        )
    if model in {"fisheye62", "fisheye"}:
        coeffs = config.get("distortion", [0.0] * 8)
        if len(coeffs) != 8:
            raise ValueError("fisheye62 cameras require 8 distortion values")
        return Fisheye62CameraModel(
            width, height, f, c, coeffs, camera_to_world_xf=camera_to_world_xf
        )
    if model in {"kannala_brandt4", "kb4"}:
        return KannalaBrandt4CameraModel(
            width,
            height,
            f,
            c,
            config.get("distortion", [0.0] * 4),
            camera_to_world_xf=camera_to_world_xf,
        )
    raise ValueError(f"Unsupported camera model: {config['model']}")


def calibration_to_jsonable(calibration: RealSenseStereoCalibration) -> Dict:
    cameras = []
    for camera in calibration.cameras:
        model = (
            "kannala_brandt4"
            if isinstance(camera, KannalaBrandt4CameraModel)
            else "pinhole"
        )
        cameras.append(
            {
                "model": model,
                "width": camera.width,
                "height": camera.height,
                "fx": float(camera.f[0]),
                "fy": float(camera.f[1]),
                "cx": float(camera.c[0]),
                "cy": float(camera.c[1]),
                "distortion": [
                    float(value) for value in getattr(camera, "coeffs", [])
                ],
                "camera_to_world_xf": np.asarray(
                    camera.camera_to_world_xf, dtype=np.float64
                ).tolist(),
            }
        )
    return {"camera_angles": list(calibration.camera_angles), "cameras": cameras}


def calibration_from_config(config: Dict) -> RealSenseStereoCalibration:
    """Build a stereo calibration from an already-loaded JSON object."""
    camera_configs = config.get("cameras")
    if not isinstance(camera_configs, list) or len(camera_configs) != 2:
        raise ValueError("Calibration JSON must contain exactly two cameras")
    cameras = [_camera_from_config(item) for item in camera_configs]
    camera_angles = config.get("camera_angles", [0.0, 0.0])
    if len(camera_angles) != 2:
        raise ValueError("camera_angles must contain exactly two values")
    baseline_mm = float(
        np.linalg.norm(
            cameras[1].camera_to_world_xf[:3, 3]
            - cameras[0].camera_to_world_xf[:3, 3]
        )
    )
    return RealSenseStereoCalibration(
        cameras=cameras,
        camera_angles=[float(angle) for angle in camera_angles],
        baseline_mm=baseline_mm,
    )


def load_stereo_calibration(path: str) -> RealSenseStereoCalibration:
    with open(path, "r", encoding="utf-8") as fp:
        return calibration_from_config(json.load(fp))


def format_calibration_summary(calibration: RealSenseStereoCalibration) -> str:
    """Return a complete, human-readable factory calibration summary."""
    lines = [
        "RealSense calibration: "
        f"device={calibration.device_name!r} serial={calibration.serial!r} "
        f"model=KANNALA_BRANDT4 baseline={calibration.baseline_mm:.2f}mm"
    ]
    for label, camera in zip(("left", "right"), calibration.cameras):
        coeffs = ",".join(f"{value:g}" for value in camera.coeffs)
        camera_to_world = np.array2string(
            np.asarray(camera.camera_to_world_xf),
            precision=8,
            separator=",",
            suppress_small=False,
            max_line_width=200,
        )
        lines.append(
            f"  {label}: {camera.width}x{camera.height} "
            f"f=({camera.f[0]:.6f},{camera.f[1]:.6f}) "
            f"c=({camera.c[0]:.6f},{camera.c[1]:.6f}) "
            f"coeffs=({coeffs}) camera_to_world={camera_to_world}"
        )
    return "\n".join(lines)


def _require_kannala_brandt4(intrinsics: FactoryIntrinsics) -> None:
    if not str(intrinsics.model).lower().endswith("kannala_brandt4"):
        raise ValueError(
            "T265 realtime inference requires KANNALA_BRANDT4 intrinsics; "
            f"received {intrinsics.model!r}"
        )


def calibration_from_factory(
    left_intrinsics: FactoryIntrinsics,
    right_intrinsics: FactoryIntrinsics,
    left_to_right: FactoryExtrinsics,
    device_name: str = "",
    serial: str = "",
) -> RealSenseStereoCalibration:
    """Convert RealSense factory calibration into UmeTrack world coordinates."""
    _require_kannala_brandt4(left_intrinsics)
    _require_kannala_brandt4(right_intrinsics)
    rotation = np.asarray(left_to_right.rotation, dtype=np.float64)
    translation_m = np.asarray(left_to_right.translation_m, dtype=np.float64)
    if rotation.shape != (3, 3) or translation_m.shape != (3,):
        raise ValueError("RealSense extrinsics must contain a 3x3 rotation and xyz translation")

    left_to_right_xf = np.eye(4, dtype=np.float64)
    left_to_right_xf[:3, :3] = rotation
    left_to_right_xf[:3, 3] = translation_m * 1000.0
    right_camera_to_world = np.linalg.inv(left_to_right_xf)
    left_camera_to_world = np.eye(4, dtype=np.float64)

    cameras = [
        KannalaBrandt4CameraModel.from_factory(
            left_intrinsics, left_camera_to_world
        ),
        KannalaBrandt4CameraModel.from_factory(
            right_intrinsics, right_camera_to_world
        ),
    ]
    return RealSenseStereoCalibration(
        cameras=cameras,
        camera_angles=[0.0, 0.0],
        baseline_mm=float(np.linalg.norm(right_camera_to_world[:3, 3])),
        device_name=device_name,
        serial=serial,
    )


def _factory_intrinsics_from_profile(profile) -> FactoryIntrinsics:
    video_profile = profile.as_video_stream_profile()
    intrinsics = video_profile.get_intrinsics()
    return FactoryIntrinsics(
        width=int(intrinsics.width),
        height=int(intrinsics.height),
        fx=float(intrinsics.fx),
        fy=float(intrinsics.fy),
        cx=float(intrinsics.ppx),
        cy=float(intrinsics.ppy),
        coeffs=tuple(float(value) for value in intrinsics.coeffs[:4]),
        model=str(intrinsics.model).lower(),
    )


def calibration_from_realsense_profiles(
    left_profile,
    right_profile,
    device_name: str = "",
    serial: str = "",
) -> RealSenseStereoCalibration:
    """Read intrinsics/extrinsics from active pyrealsense2 stream profiles."""
    left_video_profile = left_profile.as_video_stream_profile()
    right_video_profile = right_profile.as_video_stream_profile()
    extrinsics = left_video_profile.get_extrinsics_to(right_video_profile)
    # rs2_extrinsics stores its rotation array in column-major order.
    rotation = np.asarray(extrinsics.rotation, dtype=np.float64).reshape(
        (3, 3), order="F"
    )
    translation_m = np.asarray(extrinsics.translation, dtype=np.float64)
    return calibration_from_factory(
        _factory_intrinsics_from_profile(left_video_profile),
        _factory_intrinsics_from_profile(right_video_profile),
        FactoryExtrinsics(rotation, translation_m),
        device_name=device_name,
        serial=serial,
    )
