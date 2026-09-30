"""Team integration point: register recognizer factories here, not instances."""
from .engine import GestureEngine
from .recognizers.thumbs import ThumbsRecognizer

# Fresh state per hand. Append other factories here, not shared instances.
# Default thumbs up is native left-camera -Y; thresholds remain provisional.
RECOGNIZER_FACTORIES = (ThumbsRecognizer,)


def build_gesture_engine() -> GestureEngine:
    return GestureEngine(recognizer_factories=RECOGNIZER_FACTORIES)
