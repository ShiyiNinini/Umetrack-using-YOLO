"""Team integration point: register recognizer factories here, not instances."""
from .engine import GestureEngine
from .recognizers.thumbs import ThumbsRecognizer
from .recognizers.number import NumberRecognizer

# Fresh state per recognizer and hand; keep both team implementations registered.
RECOGNIZER_FACTORIES = (ThumbsRecognizer, NumberRecognizer)


def build_gesture_engine() -> GestureEngine:
    return GestureEngine(recognizer_factories=RECOGNIZER_FACTORIES)
