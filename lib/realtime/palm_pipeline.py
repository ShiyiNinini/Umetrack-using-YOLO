"""Runtime coordination between palm ROIs and temporal UmeTrack poses."""

from dataclasses import replace
from enum import Enum
from typing import Dict, Optional, Sequence, Set

from lib.realtime.palm_crop import PalmTrackMetadata


class PalmTrackingState(str, Enum):
    ABSENT = "ABSENT"
    DETECTING = "DETECTING"
    TRACKING = "TRACKING"
    RECOVERING = "RECOVERING"


class PalmRuntimeCoordinator:
    """Per-hand diagnostics and bounded single-view liveness grace."""

    def __init__(self, single_view_grace: int = 6) -> None:
        if single_view_grace < 0:
            raise ValueError("single_view_grace must be non-negative")
        self.single_view_grace = int(single_view_grace)
        self.single_view_age: Dict[int, int] = {}
        self.states = {
            0: PalmTrackingState.ABSENT,
            1: PalmTrackingState.ABSENT,
        }
        self._latest_metadata: Dict[int, PalmTrackMetadata] = {}
        self._palm_hands: Set[int] = set()
        self._roi_sources: Dict[int, str] = {}
        self._ever_tracked: Set[int] = set()

    def begin_frame(self) -> None:
        self._palm_hands = set()

    @property
    def needs_recovery_detection(self) -> bool:
        return any(age > 0 for age in self.single_view_age.values())

    def begin_detection(self, metadata: Dict[int, PalmTrackMetadata]) -> None:
        self._palm_hands = set(metadata)
        self._latest_metadata.update(metadata)
        for hand_index, palm_metadata in metadata.items():
            if palm_metadata.matched_views >= 2:
                self.single_view_age[hand_index] = 0

    def filter_confirmed_views(self, view_counts: Dict[int, int]) -> Set[int]:
        confirmed = set()
        for hand_index, count in view_counts.items():
            metadata = self._latest_metadata.get(hand_index)
            if metadata is not None:
                self._latest_metadata[hand_index] = replace(
                    metadata, matched_views=min(int(count), 2)
                )
            if count >= 2:
                self.single_view_age[hand_index] = 0
                confirmed.add(hand_index)
            elif count == 1:
                age = self.single_view_age.get(hand_index, 0) + 1
                self.single_view_age[hand_index] = age
                if age <= self.single_view_grace:
                    confirmed.add(hand_index)
            else:
                self.single_view_age[hand_index] = 0
        return confirmed

    def update_states(
        self,
        previous_hands: Set[int],
        tracked_hands: Set[int],
        detection_ran: bool,
        stereo_detected_hands: Set[int],
    ) -> None:
        for hand_index in (0, 1):
            if hand_index in tracked_hands:
                self._ever_tracked.add(hand_index)
                recovering = (
                    detection_ran
                    and hand_index in previous_hands
                    and hand_index not in stereo_detected_hands
                    and self.single_view_age.get(hand_index, 0)
                    > self.single_view_grace
                )
                self.states[hand_index] = (
                    PalmTrackingState.RECOVERING
                    if recovering
                    else PalmTrackingState.TRACKING
                )
                self._roi_sources[hand_index] = (
                    "palm"
                    if hand_index in self._palm_hands
                    and hand_index not in previous_hands
                    else "previous_pose"
                )
            elif hand_index in previous_hands or hand_index in self._ever_tracked:
                self.states[hand_index] = PalmTrackingState.RECOVERING
                self._roi_sources[hand_index] = "palm"
            else:
                self.states[hand_index] = PalmTrackingState.DETECTING
                self._roi_sources[hand_index] = "palm"

    def json_for_hand(self, hand_index: int) -> Dict:
        metadata = self._latest_metadata.get(hand_index)
        return {
            "tracking_state": self.states[hand_index].value,
            "roi_source": self._roi_sources.get(hand_index, "previous_pose"),
            "palm_score": None if metadata is None else metadata.score,
            "matched_views": 0 if metadata is None else metadata.matched_views,
            "palm_reprojection_error_px": (
                None if metadata is None else metadata.reprojection_error_px
            ),
            "single_view_age": self.single_view_age.get(hand_index, 0),
        }


def track_frame_with_palm_crops(
    tracker,
    input_frame,
    hand_model,
    bootstrap_tracking,
    camera_angles: Sequence[float],
    min_num_crops: int,
    palm_crop_cameras: Optional[Dict[int, Dict]] = None,
    palm_seed_hands: Optional[Set[int]] = None,
    calibrate_scale: bool = False,
):
    """Generate pose crops, replacing only newly seeded hands with palm ROIs."""
    crop_cameras = tracker.gen_crop_cameras(
        [view.camera for view in input_frame.views]
        if hasattr(input_frame, "views")
        else [],
        camera_angles,
        hand_model,
        bootstrap_tracking,
        min_num_crops=min_num_crops,
    )
    palm_crop_cameras = palm_crop_cameras or {}
    for hand_index in palm_seed_hands or set():
        crops = palm_crop_cameras.get(hand_index, {})
        if len(crops) >= min_num_crops:
            crop_cameras[hand_index] = crops
    if calibrate_scale:
        return tracker.track_frame_and_calibrate_scale(input_frame, crop_cameras)
    return tracker.track_frame(input_frame, hand_model, crop_cameras)
