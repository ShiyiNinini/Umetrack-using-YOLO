"""Single real-time entry point shared by all gesture recognizers."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Protocol

import numpy as np

from .features import extract_features
from .schema import (
    DYNAMIC_GESTURES, STATIC_GESTURES, GestureEvent, GestureProposal,
    GestureResult, GestureState, HandFeatures, TrackingFrame,
)


class GestureRecognizer(Protocol):
    def update(self, features: HandFeatures) -> GestureProposal | None: ...
    def reset(self) -> None: ...


RecognizerFactory = Callable[[], GestureRecognizer]


class GestureEngine:
    def __init__(self, recognizer_factories: Iterable[RecognizerFactory] = (), max_gap_s: float = 0.25,
                 bridge_s: float = 0.0):
        if not np.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive and finite")
        if not np.isfinite(bridge_s) or bridge_s < 0:
            raise ValueError("bridge_s must be zero or positive and finite")
        self._factories = tuple(recognizer_factories)
        self.max_gap_s = float(max_gap_s)
        # Invalid frames within bridge_s of the last valid one are skipped instead of resetting
        # the hand, so a brief tracking dropout mid-gesture does not discard its state.
        self.bridge_s = float(bridge_s)
        self._segment_alias: dict[int, tuple[int, int]] = {}
        self._recognizers: dict[int, tuple[GestureRecognizer, ...]] = {}
        self._previous: dict[int, HandFeatures] = {}
        self._last_phase: dict[tuple[int, int], tuple[str, str]] = {}
        self._last_timestamp: float | None = None
        self._last_frame_id: int | None = None
        self._next_event_id = 1
        self._coordinate_frame: str | None = None
        self._landmark_layout: str | None = None

    def reset(self) -> None:
        for recognizers in self._recognizers.values():
            for recognizer in recognizers:
                recognizer.reset()
        self._recognizers.clear()
        self._previous.clear()
        self._segment_alias.clear()
        self._last_phase.clear()
        self._last_timestamp = None
        self._last_frame_id = None
        self._coordinate_frame = None
        self._landmark_layout = None

    def _reset_hand(self, hand_id: int) -> None:
        for recognizer in self._recognizers.pop(hand_id, ()):
            recognizer.reset()
        self._previous.pop(hand_id, None)
        self._segment_alias.pop(hand_id, None)
        for key in tuple(self._last_phase):
            if key[0] == hand_id:
                del self._last_phase[key]

    @staticmethod
    def _validate_proposal(proposal: GestureProposal) -> None:
        if not isinstance(proposal, GestureProposal):
            raise TypeError("recognizers must return GestureProposal or None")
        if proposal.gesture not in (STATIC_GESTURES | DYNAMIC_GESTURES):
            raise ValueError(f"unsupported gesture: {proposal.gesture}")
        expected = "static" if proposal.gesture in STATIC_GESTURES else "dynamic"
        allowed = {"none", "candidate", "active"} if expected == "static" else {"none", "candidate", "completed"}
        if proposal.kind != expected or proposal.phase not in allowed:
            raise ValueError("invalid gesture proposal kind or phase")
        if not np.isfinite(proposal.score) or not 0 <= proposal.score <= 1:
            raise ValueError("proposal score must be finite in [0, 1]")
        if proposal.started_at_s is not None and not np.isfinite(proposal.started_at_s):
            raise ValueError("proposal started_at_s must be finite")

    def update(self, frame: TrackingFrame) -> GestureResult:
        if self._last_timestamp is not None and frame.timestamp_s <= self._last_timestamp:
            raise ValueError("timestamps must be strictly increasing")
        if self._last_frame_id is not None and frame.frame_id <= self._last_frame_id:
            raise ValueError("frame IDs must be strictly increasing")
        if self._coordinate_frame is None:
            self._coordinate_frame, self._landmark_layout = frame.coordinate_frame, frame.landmark_layout
        elif (frame.coordinate_frame != self._coordinate_frame or
              frame.landmark_layout != self._landmark_layout):
            raise ValueError("coordinate frame and landmark layout must remain constant")
        self._last_timestamp, self._last_frame_id = frame.timestamp_s, frame.frame_id
        seen: set[int] = set()
        proposals: list[tuple[int, int, GestureProposal]] = []
        for sample in frame.hands:
            if sample.hand_id in seen:
                raise ValueError(f"duplicate hand_id in frame: {sample.hand_id}")
            seen.add(sample.hand_id)
            previous = self._previous.get(sample.hand_id)
            bridged = previous is not None and frame.timestamp_s - previous.timestamp_s <= self.bridge_s
            if not sample.valid or sample.landmarks_world_mm is None:
                if not bridged:
                    self._reset_hand(sample.hand_id)
                continue
            # The adapter starts a new segment after any dropout; a bridged dropout keeps the old one.
            alias = self._segment_alias.get(sample.hand_id)
            if alias is not None and sample.segment_id == alias[0]:
                sample = replace(sample, segment_id=alias[1])
            elif bridged and previous.segment_id != sample.segment_id:
                self._segment_alias[sample.hand_id] = (sample.segment_id, previous.segment_id)
                sample = replace(sample, segment_id=previous.segment_id)
            if previous is not None and (previous.segment_id != sample.segment_id
                                         or previous.handedness != sample.handedness
                                         or frame.timestamp_s - previous.timestamp_s > self.max_gap_s):
                self._reset_hand(sample.hand_id)
                previous = None
            try:
                features = extract_features(sample, frame.timestamp_s, previous,
                                            frame_id=frame.frame_id, coordinate_frame=frame.coordinate_frame)
            except (ValueError, TypeError):
                self._reset_hand(sample.hand_id)
                continue
            if sample.hand_id not in self._recognizers:
                self._recognizers[sample.hand_id] = tuple(f() for f in self._factories)
            recognizers = self._recognizers[sample.hand_id]
            self._previous[sample.hand_id] = features
            for index, recognizer in enumerate(recognizers):
                proposal = recognizer.update(features)
                key = (sample.hand_id, index)
                if proposal is None:
                    self._last_phase.pop(key, None)
                    continue
                self._validate_proposal(proposal)
                if proposal.started_at_s is not None and proposal.started_at_s > frame.timestamp_s:
                    raise ValueError("proposal started_at_s cannot be in the future")
                prior = self._last_phase.get(key)
                if proposal.phase == "completed":
                    emit = prior != (proposal.gesture, "completed")
                else:
                    emit = False
                self._last_phase[key] = (proposal.gesture, proposal.phase)
                if proposal.kind == "dynamic" and proposal.phase == "completed" and emit:
                    proposals.append((sample.hand_id, index, proposal))
                elif proposal.kind == "static" and proposal.phase == "active":
                    proposals.append((sample.hand_id, index, proposal))
        for hand_id in set(self._recognizers) - seen:
            self._reset_hand(hand_id)
        states: list[GestureState] = []
        events: list[GestureEvent] = []
        for hand_id in sorted(seen):
            static = [p for h, _, p in proposals if h == hand_id and p.kind == "static"]
            dynamic = [p for h, _, p in proposals if h == hand_id and p.kind == "dynamic"]
            if len({p.gesture for p in static}) == 1:
                p = static[0]
                since = float(p.started_at_s) if p.started_at_s is not None else None
                states.append(GestureState(hand_id, p.gesture, float(p.score), since))
            if len({p.gesture for p in dynamic}) == 1:
                p = dynamic[0]
                since = float(p.started_at_s) if p.started_at_s is not None else None
                events.append(GestureEvent(self._next_event_id, hand_id, p.gesture,
                                           frame.timestamp_s, float(p.score), since))
                self._next_event_id += 1
        return GestureResult(frame.frame_id, frame.timestamp_s, tuple(states), tuple(events))
