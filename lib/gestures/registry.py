"""Team integration point: register recognizer factories here, not instances."""
from .engine import GestureEngine
from .recognizers.number import NumberRecognizer

# Example after implementation: from .recognizers.swipe import SwipeRecognizer
# RECOGNIZER_FACTORIES = (SwipeRecognizer, ClickRecognizer, ...)
# Empty intentionally: the interface does not pretend to recognize gestures.
RECOGNIZER_FACTORIES = (NumberRecognizer,)


def build_gesture_engine() -> GestureEngine:
    return GestureEngine(recognizer_factories=RECOGNIZER_FACTORIES)
