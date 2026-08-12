"""Virtual-pinhole rectification for hand detection on fisheye images.

MediaPipe's hand models are trained on regular-FOV photographs and struggle
with the strong distortion of T265 fisheye images. The detector therefore runs
on a rectified virtual pinhole view of the fisheye centre, while UmeTrack keeps
consuming the raw fisheye frames. Detected landmarks are mapped back into
original fisheye pixel coordinates, so triangulation and verification are
unaffected by the detour.
"""

import math

import cv2
import numpy as np

from lib.common.camera import CameraModel, PinholePlaneCameraModel


class FisheyeDetectionRectifier:
    def __init__(
        self,
        fisheye_camera: CameraModel,
        width: int = 640,
        height: int = 480,
        fov_deg: float = 100.0,
    ) -> None:
        if not 10.0 < fov_deg < 180.0:
            raise ValueError("fov_deg must be between 10 and 180 degrees")
        focal = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        self.fisheye = fisheye_camera
        self.pinhole = PinholePlaneCameraModel(
            width,
            height,
            (focal, focal),
            (width / 2.0, height / 2.0),
            [],
            camera_to_world_xf=fisheye_camera.camera_to_world_xf,
        )
        us, vs = np.meshgrid(np.arange(width), np.arange(height))
        pixels = np.stack([us, vs], axis=-1).astype(np.float64).reshape(-1, 2)
        source = fisheye_camera.eye_to_window(self.pinhole.window_to_eye(pixels))
        self._map_x = source[:, 0].reshape(height, width).astype(np.float32)
        self._map_y = source[:, 1].reshape(height, width).astype(np.float32)

    def rectify(self, image: np.ndarray) -> np.ndarray:
        return cv2.remap(image, self._map_x, self._map_y, cv2.INTER_LINEAR)

    def pixels_to_fisheye(self, pixels: np.ndarray) -> np.ndarray:
        """Map landmark pixels from the rectified view back to fisheye pixels."""
        rays = self.pinhole.window_to_eye(np.asarray(pixels, dtype=np.float64))
        return np.asarray(self.fisheye.eye_to_window(rays), dtype=np.float64)
