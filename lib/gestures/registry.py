"""Team integration point: register recognizer factories here, not instances."""
from dataclasses import replace

from .engine import GestureEngine
from .schema import GestureResult
from .recognizers.thumbs import ThumbsRecognizer
from .recognizers.number import NumberRecognizer
from .recognizers.single_click import SingleClickRecognizer

# Fresh state per recognizer and hand; keep all team implementations registered.
RECOGNIZER_FACTORIES = (ThumbsRecognizer, NumberRecognizer, SingleClickRecognizer)

# Frames where YOLO runs on CPU take ~0.3 s; the engine's 0.25 s default treated each one
# as a lost hand and reset every gesture about twice a second. Real tracking loss still
# resets via the adapter's segment change.
MAX_FRAME_GAP_S = 0.6


class SwipeAwareEngine:
    """Runs swipe in its own engine so its dropout bridging and return suppression never change
    the other gestures, then merges both results into one GestureResult."""

    def __init__(self, base: GestureEngine, swipe: GestureEngine, return_suppression_s: float = 0.0):
        self.base, self.swipe = base, swipe
        self.return_suppression_s = float(return_suppression_s)
        self._last_swipe = {}
        self._next_event_id = 1

    def reset(self) -> None:
        self.base.reset()
        self.swipe.reset()
        self._last_swipe.clear()

    def update(self, frame) -> GestureResult:
        base, swipe = self.base.update(frame), self.swipe.update(frame)
        events = list(base.events)
        for event in swipe.events:
            # Bringing the hand back after a swipe looks like an opposite swipe; drop it.
            last = self._last_swipe.get(event.hand_id)
            if (last is not None and last[1] != event.gesture
                    and event.timestamp_s - last[0] < self.return_suppression_s):
                continue
            self._last_swipe[event.hand_id] = (event.timestamp_s, event.gesture)
            events.append(event)
        numbered = []
        for event in events:
            numbered.append(replace(event, event_id=self._next_event_id))
            self._next_event_id += 1
        return GestureResult(frame.frame_id, frame.timestamp_s, base.states + swipe.states, tuple(numbered))


def build_gesture_engine(*, swipe_config=None):
    base = GestureEngine(recognizer_factories=RECOGNIZER_FACTORIES, max_gap_s=MAX_FRAME_GAP_S)
    if swipe_config is None:
        return base
    # Experimental swipe is opt-in (--swipe); it applies its own max_gap_s internally
    from .recognizers.swipe import SwipeRecognizer
    swipe = GestureEngine(recognizer_factories=(lambda: SwipeRecognizer(swipe_config),),
                          max_gap_s=MAX_FRAME_GAP_S, bridge_s=swipe_config.dropout_bridge_s)
    return SwipeAwareEngine(base, swipe, swipe_config.return_suppression_s)
