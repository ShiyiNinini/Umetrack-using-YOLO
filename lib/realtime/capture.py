"""OpenCV/RealSense sources and low-latency latest-frame capture."""

from dataclasses import dataclass
import math
import os
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
import time
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from lib.realtime.calibration import (
    calibration_from_realsense_profiles,
    format_calibration_summary,
)


@dataclass(frozen=True)
class StereoFrame:
    left: np.ndarray
    right: np.ndarray
    left_time: float
    right_time: float

    @property
    def timestamp_delta_ms(self) -> float:
        return abs(self.left_time - self.right_time) * 1000.0


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def split_side_by_side_frame(image: np.ndarray, timestamp: float) -> StereoFrame:
    gray = to_gray(image)
    if gray.shape[1] < 2 or gray.shape[1] % 2 != 0:
        raise ValueError(
            f"Expected an even-width side-by-side stereo image, got {gray.shape}"
        )
    mid_x = gray.shape[1] // 2
    return StereoFrame(
        left=gray[:, :mid_x].copy(),
        right=gray[:, mid_x:].copy(),
        left_time=timestamp,
        right_time=timestamp,
    )


class OpenCVStereoCapture:
    def __init__(
        self,
        left_camera: int,
        right_camera: int,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self._left = cv2.VideoCapture(left_camera)
        self._right = cv2.VideoCapture(right_camera)
        if not self._left.isOpened():
            raise RuntimeError(f"Could not open left camera index {left_camera}")
        if not self._right.isOpened():
            raise RuntimeError(f"Could not open right camera index {right_camera}")
        for capture in (self._left, self._right):
            if width is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height is not None:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def close(self) -> None:
        self._left.release()
        self._right.release()

    def frames(self) -> Iterator[StereoFrame]:
        while True:
            left_ok, left_bgr = self._left.read()
            left_time = time.perf_counter()
            right_ok, right_bgr = self._right.read()
            right_time = time.perf_counter()
            if not left_ok or not right_ok:
                raise RuntimeError("Failed to read synchronized stereo frames")
            yield StereoFrame(
                left=to_gray(left_bgr),
                right=to_gray(right_bgr),
                left_time=left_time,
                right_time=right_time,
            )


class StereoVideoCapture:
    def __init__(
        self, left_video, right_video, strict_frame_count: bool = True
    ) -> None:
        self._left = cv2.VideoCapture(str(left_video))
        self._right = cv2.VideoCapture(str(right_video))
        left_open = self._left.isOpened()
        right_open = self._right.isOpened()
        if not left_open or not right_open:
            failed_side = "left" if not left_open else "right"
            failed_path = left_video if failed_side == "left" else right_video
            self.close()
            raise RuntimeError(
                f"Could not open {failed_side} video {failed_path}. "
                "Verify that the file exists and OpenCV supports its codec."
            )

        left_width = self._left.get(cv2.CAP_PROP_FRAME_WIDTH)
        right_width = self._right.get(cv2.CAP_PROP_FRAME_WIDTH)
        left_height = self._left.get(cv2.CAP_PROP_FRAME_HEIGHT)
        right_height = self._right.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if (left_width, left_height) != (right_width, right_height):
            self.close()
            raise ValueError(
                "Stereo video dimensions must match: "
                f"left={int(left_width)}x{int(left_height)}, "
                f"right={int(right_width)}x{int(right_height)}"
            )

        left_fps = self._left.get(cv2.CAP_PROP_FPS)
        right_fps = self._right.get(cv2.CAP_PROP_FPS)
        if (
            not math.isfinite(left_fps)
            or not math.isfinite(right_fps)
            or left_fps <= 0
            or right_fps <= 0
            or abs(left_fps - right_fps) > 1e-3
        ):
            self.close()
            raise ValueError(
                "Stereo video FPS must be positive and match: "
                f"left={left_fps}, right={right_fps}"
            )
        self._fps = left_fps

        left_count = self._left.get(cv2.CAP_PROP_FRAME_COUNT)
        right_count = self._right.get(cv2.CAP_PROP_FRAME_COUNT)
        if strict_frame_count and left_count != right_count:
            self.close()
            raise ValueError(
                "Stereo video frame counts must match: "
                f"left={left_count}, right={right_count}"
            )
        self._expected_frame_count = left_count if strict_frame_count else None

    def close(self) -> None:
        self._left.release()
        self._right.release()

    def frames(self) -> Iterator[StereoFrame]:
        frame_index = 0
        while True:
            left_ok, left_image = self._left.read()
            right_ok, right_image = self._right.read()
            if not left_ok and not right_ok:
                if (
                    self._expected_frame_count is not None
                    and frame_index < self._expected_frame_count
                ):
                    raise RuntimeError(
                        "both streams failed early at frame "
                        f"{frame_index}; expected {self._expected_frame_count} frames"
                    )
                return
            if left_ok != right_ok:
                failed_side = "left" if not left_ok else "right"
                raise RuntimeError(
                    f"Synchronized stereo videos ended early on the {failed_side} "
                    f"side at frame {frame_index}"
                )
            timestamp = frame_index / self._fps
            yield StereoFrame(
                left=to_gray(left_image),
                right=to_gray(right_image),
                left_time=timestamp,
                right_time=timestamp,
            )
            frame_index += 1


class OpenCVSingleCapture:
    def __init__(
        self,
        camera: int,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self._camera = camera
        self._capture = cv2.VideoCapture(camera)
        if not self._capture.isOpened():
            raise RuntimeError(
                f"Could not open camera index {camera}. On macOS, check "
                "System Settings > Privacy & Security > Camera and allow "
                "Terminal/iTerm or the app running this command."
            )
        if width is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def close(self) -> None:
        self._capture.release()

    def frames(self) -> Iterator[Tuple[np.ndarray, float]]:
        while True:
            ok, image = self._capture.read()
            timestamp = time.perf_counter()
            if not ok:
                raise RuntimeError(f"Failed to read frame from camera {self._camera}")
            yield image, timestamp


def configure_realsense_python_path() -> Optional[str]:
    candidates = [
        os.environ.get("REALSENSE_PYTHON_PATH"),
        os.path.expanduser("~/librealsense/build-py39/wrappers/python"),
        os.path.expanduser("~/librealsense/build/wrappers/python"),
    ]
    for path in candidates:
        if not path or not os.path.isdir(path):
            continue
        if path not in sys.path:
            sys.path.insert(0, path)
        return path
    return None


class RealSenseStereoCapture:
    def __init__(
        self,
        stream: str = "infrared",
        width: int = 848,
        height: int = 800,
        fps: int = 30,
        exposure_us: Optional[float] = None,
        gain: Optional[float] = None,
    ) -> None:
        configure_realsense_python_path()
        import pyrealsense2 as rs

        self._rs = rs
        self._pipeline = rs.pipeline()
        self._config = rs.config()
        self._stream = stream
        if stream == "infrared":
            self._config.enable_stream(
                rs.stream.fisheye, 1, width, height, rs.format.y8, fps
            )
            self._config.enable_stream(
                rs.stream.fisheye, 2, width, height, rs.format.y8, fps
            )
        elif stream == "color_depth":
            self._config.enable_stream(
                rs.stream.color, width, height, rs.format.bgr8, fps
            )
            self._config.enable_stream(
                rs.stream.depth, width, height, rs.format.z16, fps
            )
        else:
            raise ValueError("--realsense-stream must be infrared or color_depth")

        active_profile = self._pipeline.start(self._config)
        if stream == "infrared" and (exposure_us is not None or gain is not None):
            try:
                sensor = active_profile.get_device().query_sensors()[0]
                sensor.set_option(rs.option.enable_auto_exposure, 0)
                if exposure_us is not None:
                    sensor.set_option(rs.option.exposure, float(exposure_us))
                if gain is not None:
                    sensor.set_option(rs.option.gain, float(gain))
            except Exception as error:
                print(f"Manual exposure not applied: {error}", file=sys.stderr)
        self.calibration = None
        if stream == "infrared":
            left_profile = active_profile.get_stream(rs.stream.fisheye, 1)
            right_profile = active_profile.get_stream(rs.stream.fisheye, 2)
            device = active_profile.get_device()
            self.calibration = calibration_from_realsense_profiles(
                left_profile,
                right_profile,
                device_name=device.get_info(rs.camera_info.name),
                serial=device.get_info(rs.camera_info.serial_number),
            )
            print(format_calibration_summary(self.calibration), file=sys.stderr)

    def close(self) -> None:
        self._pipeline.stop()

    def frames(self) -> Iterator[StereoFrame]:
        while True:
            frames = self._pipeline.wait_for_frames()
            timestamp = time.perf_counter()
            if self._stream == "infrared":
                left_frame = frames.get_fisheye_frame(1)
                right_frame = frames.get_fisheye_frame(2)
                if not left_frame or not right_frame:
                    raise RuntimeError("Failed to read both RealSense fisheye streams")
                left = np.asanyarray(left_frame.get_data())
                right = np.asanyarray(right_frame.get_data())
            else:
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    raise RuntimeError("Failed to read RealSense color/depth streams")
                left = to_gray(np.asanyarray(color_frame.get_data()))
                right = cv2.convertScaleAbs(
                    np.asanyarray(depth_frame.get_data()), alpha=0.03
                )
            yield StereoFrame(left, right, timestamp, timestamp)


def make_stereo_capture(args):
    if args.source == "opencv":
        return OpenCVStereoCapture(
            args.left_camera,
            args.right_camera,
            width=args.width,
            height=args.height,
        )
    if args.source == "realsense":
        return RealSenseStereoCapture(
            stream=args.realsense_stream,
            width=args.width or args.realsense_width,
            height=args.height or args.realsense_height,
            fps=args.realsense_fps,
            exposure_us=getattr(args, "fisheye_exposure_us", None),
            gain=getattr(args, "fisheye_gain", None),
        )
    raise ValueError(f"Unsupported source: {args.source}")


def replace_latest(queue: Queue, item) -> None:
    try:
        queue.put_nowait(item)
        return
    except Full:
        pass
    try:
        queue.get_nowait()
    except Empty:
        pass
    queue.put_nowait(item)


class _CaptureFailure:
    def __init__(self, error: BaseException) -> None:
        self.error = error


class LatestFrameCapture:
    """Read a capture source in the background and expose only its newest frame."""

    def __init__(self, source) -> None:
        self.source = source
        self._queue: Queue = Queue(maxsize=1)
        self._stop = Event()
        self._thread = Thread(target=self._capture_loop, daemon=True)
        self._started = False

    def _capture_loop(self) -> None:
        try:
            for frame in self.source.frames():
                if self._stop.is_set():
                    break
                replace_latest(self._queue, frame)
        except BaseException as error:  # Propagate device errors to the consumer.
            if not self._stop.is_set():
                replace_latest(self._queue, _CaptureFailure(error))

    def frames(self) -> Iterator:
        if not self._started:
            self._thread.start()
            self._started = True
        while not self._stop.is_set():
            item = self._queue.get()
            if isinstance(item, _CaptureFailure):
                raise item.error
            yield item

    def close(self) -> None:
        self._stop.set()
        self.source.close()
        if self._started:
            self._thread.join(timeout=2.0)
