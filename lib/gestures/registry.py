"""Team integration point: register recognizer factories here, not instances."""
from .engine import GestureEngine
from .recognizers.number import NumberRecognizer
from .recognizers.single_click import SingleClickRecognizer

# Add further factories as they are implemented, e.g. SwipeRecognizer or ThumbsUpRecognizer.
RECOGNIZER_FACTORIES = (NumberRecognizer, SingleClickRecognizer)


def build_gesture_engine() -> GestureEngine:
    return GestureEngine(recognizer_factories=RECOGNIZER_FACTORIES)
