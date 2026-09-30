"""Synthetic shared-engine checks; not an accuracy benchmark."""

import unittest
import numpy as np
from lib.gestures import GestureEngine, HandSample, TrackingFrame, ThumbConfig
from lib.gestures.registry import build_gesture_engine
from lib.gestures.recognizers.thumbs import ThumbsRecognizer
from lib.landmark_features.geometry import FINGER_CHAINS


def points(up=True, opened=False):
    p = np.zeros((21, 3))
    for x, (a, b, c, tip) in zip((30, 10, -10, -30), FINGER_CHAINS.values()):
        p[a] = (x, 60, 0)
        p[b] = p[a] + (0, 25, 0)
        p[c] = p[b] + ((0, 20, 0) if opened else (0, 0, -20))
        p[tip] = p[c] + ((0, 20, 0) if opened else (0, -20, 0))
    p[6], p[7], p[0], p[20] = (40, 20, 0), (40, 55, 0), (40, 90, 0), (0, 40, 0)
    if up:
        p = p @ np.diag([-1, -1, 1])
    return p + (0, 0, 500)


def hand(index=0, up=True, segment=0, p=None):
    return HandSample(index, "left" if index == 0 else "right", segment, True,
                      points(up) if p is None else p)


def frame(index, timestamp, *hands):
    return TrackingFrame(index, timestamp, hands)


class SharedThumbTests(unittest.TestCase):
    def test_registry_recognizes_both_hands_after_hold(self):
        engine = build_gesture_engine()
        for i, t in enumerate((0., .06, .12)):
            result = engine.update(frame(i, t, hand(), hand(1, up=False)))
            if i < 2:
                self.assertEqual(result.states, ())
        self.assertEqual([(s.hand_id, s.gesture) for s in result.states],
                         [(0, "thumbs_up"), (1, "thumbs_down")])
        self.assertEqual(result.events, ())
        self.assertEqual(len(engine.update(frame(3, .18, hand(), hand(1, up=False))).states), 2)

    def test_release_and_label_change_restart_hold(self):
        engine = build_gesture_engine()
        engine.update(frame(0, 0, hand()))
        self.assertEqual(len(engine.update(frame(1, .12, hand())).states), 1)
        self.assertEqual(engine.update(frame(2, .18, hand(up=False))).states, ())
        self.assertEqual(engine.update(frame(3, .30, hand(up=False))).states[0].gesture, "thumbs_down")
        self.assertEqual(engine.update(frame(4, .36, hand(p=points(opened=True)))).states, ())

    def test_loss_resets_only_missing_hand(self):
        engine = build_gesture_engine()
        engine.update(frame(0, 0, hand(), hand(1)))
        engine.update(frame(1, .12, hand(), hand(1)))
        result = engine.update(frame(2, .18, hand(1)))
        self.assertEqual([s.hand_id for s in result.states], [1])
        result = engine.update(frame(3, .24, hand(), hand(1)))
        self.assertEqual([s.hand_id for s in result.states], [1])

    def test_segment_and_long_gap_reset_confirmation(self):
        for segment, timestamp in ((1, .18), (0, .5)):
            engine = build_gesture_engine()
            engine.update(frame(0, 0, hand()))
            engine.update(frame(1, .12, hand()))
            self.assertEqual(engine.update(frame(2, timestamp, hand(segment=segment))).states, ())

    def test_nonconsecutive_frame_ids_use_elapsed_time(self):
        engine = build_gesture_engine()
        engine.update(frame(0, 0, hand()))
        self.assertEqual(len(engine.update(frame(4, .12, hand())).states), 1)

    def test_degenerate_finger_is_unmatched(self):
        p = points(); p[9] = p[8]
        self.assertEqual(build_gesture_engine().update(frame(0, 0, hand(p=p))).states, ())

    def test_coordinate_mismatch_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "coordinate frame"):
            build_gesture_engine().update(TrackingFrame(0, 0, (hand(),), coordinate_frame="gravity_world"))

    def test_empty_engine_and_configurable_factory(self):
        self.assertEqual(GestureEngine().update(frame(0, 0, hand())).states, ())
        engine = GestureEngine((lambda: ThumbsRecognizer(config=ThumbConfig(hold_seconds=0)),))
        self.assertEqual(engine.update(frame(0, 0, hand())).states[0].gesture, "thumbs_up")


if __name__ == "__main__":
    unittest.main()
