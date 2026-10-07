"""Team integration point: register recognizer factories here, not instances."""
from .engine import GestureEngine

# Example after implementation: from .recognizers.swipe import SwipeRecognizer
# RECOGNIZER_FACTORIES = (SwipeRecognizer, ClickRecognizer, ...)
# Empty intentionally: the interface does not pretend to recognize gestures.
RECOGNIZER_FACTORIES = ()


def build_gesture_engine(*, swipe_config=None) -> GestureEngine:
    factories = RECOGNIZER_FACTORIES
    if swipe_config is not None:
        from .recognizers.swipe import SwipeRecognizer
        factories = factories + (lambda: SwipeRecognizer(swipe_config),)
    return GestureEngine(recognizer_factories=factories,
                         max_gap_s=swipe_config.max_gap_s if swipe_config is not None else 0.25)
