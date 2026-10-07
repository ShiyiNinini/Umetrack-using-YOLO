"""Team integration point: register recognizer factories here, not instances."""
from .engine import GestureEngine
from .recognizers.thumbs import ThumbsRecognizer
from .recognizers.number import NumberRecognizer
from .recognizers.single_click import SingleClickRecognizer

# Fresh state per recognizer and hand; keep all team implementations registered.
RECOGNIZER_FACTORIES = (ThumbsRecognizer, NumberRecognizer, SingleClickRecognizer)

# Frames where YOLO runs on CPU take ~0.3 s; the engine's 0.25 s default treated each one
# as a lost hand and reset every gesture about twice a second. Real tracking loss still
# resets via the adapter's segment change.
MAX_FRAME_GAP_S = 0.6


def build_gesture_engine(*, swipe_config=None) -> GestureEngine:
    factories = RECOGNIZER_FACTORIES
    if swipe_config is not None:
        # Experimental swipe is opt-in (--swipe); it applies its own max_gap_s internally.
        from .recognizers.swipe import SwipeRecognizer
        factories = factories + (lambda: SwipeRecognizer(swipe_config),)
    return GestureEngine(recognizer_factories=factories, max_gap_s=MAX_FRAME_GAP_S)
