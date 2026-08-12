"""Per-hand coordination between the bootstrap detector and the tracker.

UmeTrack's public tracker cannot report tracking loss: it stamps every crop
with ``hand_confidence=1.0``, so a crop generated from a stale pose keeps
"succeeding" after the hand left the view. The coordinator therefore treats the
bootstrap detector as a liveness verifier: a tracked hand that repeatedly fails
verification on detection frames is dropped, and any newly detected hand is
adopted immediately. This is what allows switching hands and tracking both
hands at once.
"""

from enum import Enum
from typing import Dict, Optional, Set, Tuple

import numpy as np


def _mirror_hand_pose(pose):
    """Convert a coarse wrist pose between left/right hand index conventions.

    coarse_wrist_pose pre-mirrors the x column for right hands (UmeTrack
    mirrors it again internally), so re-indexing a pose flips that column.
    """
    wrist_xform = np.array(pose.wrist_xform, copy=True)
    wrist_xform[:3, 0] *= -1.0
    return pose._replace(wrist_xform=wrist_xform)


class TrackingMode(str, Enum):
    DETECTING = "DETECTING"
    TRACKING = "TRACKING"


class MultiHandTrackingCoordinator:
    def __init__(
        self,
        verify_interval: int = 30,
        search_interval: int = 10,
        max_misses: int = 2,
        max_wrist_distance_mm: float = 150.0,
        min_hand_separation_mm: float = 80.0,
        collapse_distance_mm: float = 60.0,
        collapse_frames: int = 15,
        suspend_frames: int = 60,
        resume_distance_mm: float = 150.0,
    ) -> None:
        if verify_interval <= 0 or search_interval <= 0 or max_misses <= 0:
            raise ValueError("Intervals and miss limits must be positive")
        if max_wrist_distance_mm <= 0 or min_hand_separation_mm <= 0:
            raise ValueError("Distance thresholds must be positive")
        if collapse_distance_mm <= 0 or collapse_frames <= 0:
            raise ValueError("Collapse thresholds must be positive")
        if suspend_frames < 0 or resume_distance_mm <= 0:
            raise ValueError("Suspend/resume thresholds must be non-negative")
        self.verify_interval = verify_interval
        self.search_interval = search_interval
        self.max_misses = max_misses
        self.max_wrist_distance_mm = max_wrist_distance_mm
        self.min_hand_separation_mm = min_hand_separation_mm
        self.collapse_distance_mm = collapse_distance_mm
        self.collapse_frames = collapse_frames
        self.suspend_frames = suspend_frames
        self.resume_distance_mm = resume_distance_mm
        self._miss_counts: Dict[int, int] = {}
        self._adoption_order: Dict[int, int] = {}
        self._adoption_counter = 0
        self._collapse_streak = 0
        self._suspended: Dict[int, list] = {}

    def should_detect(self, frame_index: int, num_tracked: int) -> bool:
        if num_tracked == 0:
            return True
        if num_tracked < 2:
            return frame_index % self.search_interval == 0
        return frame_index % self.verify_interval == 0

    def mode(self, num_tracked: int) -> TrackingMode:
        return TrackingMode.TRACKING if num_tracked else TrackingMode.DETECTING

    def merge(
        self,
        previous: Dict[int, "SingleHandPose"],
        detected: Dict[int, "SingleHandPose"],
        detection_ran: bool,
        confirmed: Optional[Set[int]] = None,
    ) -> Tuple[Dict[int, "SingleHandPose"], Set[int]]:
        """Combine tracked poses with fresh detections into bootstrap poses.

        ``confirmed`` carries weaker single-view liveness evidence: hands in it
        count as verified even without a full stereo detection. Returns the
        poses to seed this frame's crops with and the set of hand indices that
        were dropped because they kept failing verification.
        """
        self._age_suspended()
        if not detection_ran:
            bootstrap = dict(previous)
            dropped = self._resolve_collapse(bootstrap)
            return bootstrap, dropped
        if confirmed is None:
            confirmed = set()

        bootstrap: Dict[int, "SingleHandPose"] = {}
        dropped: Set[int] = set()
        for hand_idx, previous_pose in previous.items():
            detected_pose = detected.get(hand_idx)
            stereo_match = detected_pose is not None and self._wrists_agree(
                previous_pose, detected_pose
            )
            if stereo_match or hand_idx in confirmed:
                self._miss_counts[hand_idx] = 0
                bootstrap[hand_idx] = previous_pose
                continue
            misses = self._miss_counts.get(hand_idx, 0) + 1
            self._miss_counts[hand_idx] = misses
            if misses < self.max_misses:
                bootstrap[hand_idx] = previous_pose
            elif detected_pose is not None:
                # Same hand index detected far away: re-seed at the new spot.
                self._miss_counts[hand_idx] = 0
                bootstrap[hand_idx] = detected_pose
                dropped.add(hand_idx)
            else:
                # Suspend instead of forgetting: a hand occluded during a
                # crossing reappears near where it vanished and should resume
                # under its original index without a full re-bootstrap.
                self._suspend(hand_idx, previous_pose)
                dropped.add(hand_idx)

        for hand_idx, detected_pose in detected.items():
            if hand_idx in previous:
                continue
            # A "new" hand right on top of an existing track is almost always
            # a duplicate/mislabelled detection of that same physical hand
            # (typical when hands cross). Adopting it would collapse both
            # tracks onto one hand, so keep searching instead.
            too_close = any(
                self._wrist_distance(detected_pose, pose)
                < self.min_hand_separation_mm
                for pose in bootstrap.values()
            )
            if too_close:
                continue
            resume_idx = self._match_suspended(hand_idx, detected_pose)
            if resume_idx is not None and resume_idx not in bootstrap:
                # Position continuity outranks the detector's handedness
                # label: resume under the suspended hand's original index.
                del self._suspended[resume_idx]
                if resume_idx != hand_idx:
                    detected_pose = _mirror_hand_pose(detected_pose)
                hand_idx = resume_idx
            self._miss_counts[hand_idx] = 0
            self._adoption_counter += 1
            self._adoption_order[hand_idx] = self._adoption_counter
            bootstrap[hand_idx] = detected_pose
        dropped |= self._resolve_collapse(bootstrap)
        return bootstrap, dropped

    def _age_suspended(self) -> None:
        for hand_idx in list(self._suspended):
            self._suspended[hand_idx][1] -= 1
            if self._suspended[hand_idx][1] <= 0:
                del self._suspended[hand_idx]

    def _suspend(self, hand_idx: int, pose) -> None:
        if self.suspend_frames > 0:
            self._suspended[hand_idx] = [pose, self.suspend_frames]

    def _match_suspended(self, detected_idx: int, detected_pose) -> Optional[int]:
        """Find a suspended hand this detection resumes.

        A same-index match may resume from further away; overriding the
        detector's handedness label needs tight proximity, otherwise a genuine
        hand switch would wrongly inherit the departed hand's identity.
        """
        best_idx, best_distance = None, float("inf")
        for hand_idx, (pose, _ttl) in self._suspended.items():
            limit = (
                self.resume_distance_mm
                if hand_idx == detected_idx
                else self.min_hand_separation_mm
            )
            distance = self._wrist_distance(detected_pose, pose)
            if distance <= limit and distance < best_distance:
                best_idx, best_distance = hand_idx, distance
        return best_idx

    def _resolve_collapse(self, bootstrap: Dict[int, "SingleHandPose"]) -> Set[int]:
        """Drop one track when both sit on the same physical hand too long.

        Runs every frame (not only on detection frames) so a collapse is
        resolved in ``collapse_frames`` frames instead of several verification
        cycles. The weaker track loses: more verification misses, then the more
        recently adopted one.
        """
        if len(bootstrap) != 2:
            self._collapse_streak = 0
            return set()
        separation = self._wrist_distance(bootstrap[0], bootstrap[1])
        if separation >= self.collapse_distance_mm:
            self._collapse_streak = 0
            return set()
        self._collapse_streak += 1
        if self._collapse_streak < self.collapse_frames:
            return set()
        self._collapse_streak = 0
        loser = max(
            bootstrap,
            key=lambda idx: (
                self._miss_counts.get(idx, 0),
                self._adoption_order.get(idx, 0),
            ),
        )
        self._suspend(loser, bootstrap[loser])
        del bootstrap[loser]
        self._miss_counts[loser] = 0
        return {loser}

    def _wrist_distance(self, pose_a, pose_b) -> float:
        wrist_a = np.asarray(pose_a.wrist_xform)[:3, 3]
        wrist_b = np.asarray(pose_b.wrist_xform)[:3, 3]
        return float(np.linalg.norm(wrist_a - wrist_b))

    def _wrists_agree(self, pose_a, pose_b) -> bool:
        return self._wrist_distance(pose_a, pose_b) <= self.max_wrist_distance_mm
