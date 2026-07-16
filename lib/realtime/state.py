"""Small state machine for detection, tracking, and relocalization."""

from enum import Enum


class TrackingMode(str, Enum):
    DETECTING = "DETECTING"
    TRACKING = "TRACKING"


class TrackingStateMachine:
    def __init__(self, relocalize_interval: int = 30, max_failures: int = 3) -> None:
        if relocalize_interval <= 0 or max_failures <= 0:
            raise ValueError("Tracking intervals and failure limits must be positive")
        self.relocalize_interval = relocalize_interval
        self.max_failures = max_failures
        self.mode = TrackingMode.DETECTING
        self.consecutive_failures = 0

    def should_detect(self, frame_index: int) -> bool:
        return self.mode == TrackingMode.DETECTING or (
            frame_index > 0 and frame_index % self.relocalize_interval == 0
        )

    def on_detection(self, success: bool) -> None:
        if success:
            self.mode = TrackingMode.TRACKING
            self.consecutive_failures = 0

    def on_tracking(self, success: bool) -> None:
        if success:
            self.mode = TrackingMode.TRACKING
            self.consecutive_failures = 0
            return
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.max_failures:
            self.mode = TrackingMode.DETECTING
            self.consecutive_failures = 0
