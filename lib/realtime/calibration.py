"""RealSense fisheye projection and factory-calibration conversion."""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from lib.common.camera import CameraModel, NoDistortion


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
