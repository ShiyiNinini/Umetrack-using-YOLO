"""Team integration point: register recognizer factories here, not instances."""
from .engine import GestureEngine

# Example after implementation: from .recognizers.swipe import SwipeRecognizer
# RECOGNIZER_FACTORIES = (SwipeRecognizer, ClickRecognizer, ...)
# Empty intentionally: the interface does not pretend to recognize gestures.
RECOGNIZER_FACTORIES = ()


def build_gesture_engine() -> GestureEngine:
    return GestureEngine(recognizer_factories=RECOGNIZER_FACTORIES)
