"""Synthetic state-machine checks for the single-click (pinch) recognizer; not an accuracy benchmark."""

import unittest

import numpy as np

from lib.gestures import HandSample, TrackingFrame
from lib.gestures.features import extract_features
from lib.gestures.recognizers.single_click import INDEX_TIP, THUMB_TIP, SingleClickRecognizer
from lib.gestures.registry import RECOGNIZER_FACTORIES, build_gesture_engine
from lib.landmark_features.geometry import FINGER_CHAINS

DT = 1 / 30  # 30 fps


def open_hand(offset=(0.0, 0.0, 0.0)):
    """Flat open hand in millimetres; thumb and index tips clearly apart."""
    p = np.zeros((21, 3))
    for x, (a, b, c, tip) in zip((30, 10, -10, -30), FINGER_CHAINS.values()):
        p[a] = (x, 60, 0)
        p[b] = p[a] + (0, 25, 0)
        p[c] = p[b] + (0, 20, 0)
        p[tip] = p[c] + (0, 20, 0)
    p[6], p[7], p[0], p[20] = (70, 20, 0), (70, 55, 0), (70, 90, 0), (0, 40, 0)
    return p + (0, 0, 500) + np.asarray(offset)


def pinched_hand(offset=(0.0, 0.0, 0.0)):
    p = open_hand(offset)
    p[THUMB_TIP] = p[INDEX_TIP] + (0, 0, 3)  # thumb tip touching index tip
    return p


class Driver:
    """Feeds poses to one recognizer at 30 fps and records proposals."""

    def __init__(self, recognizer=None):
        self.recognizer = recognizer or SingleClickRecognizer()
        self.t = 0.0
        self.previous = None

    def feed(self, pose_fn, frames, move_mm_per_frame=0.0):
        out = []
        for _ in range(frames):
            offset = (move_mm_per_frame * self.t / DT, 0.0, 0.0)
            sample = HandSample(1, "right", 0, True, pose_fn(offset))
            features = extract_features(sample, self.t, self.previous)
            self.previous = features
            out.append(self.recognizer.update(features))
            self.t += DT
        return out


def completed(proposals):
    return [p for p in proposals if p is not None and p.phase == "completed"]


class SingleClickTests(unittest.TestCase):
    def test_pinch_distance_open_vs_pinched(self):
        rec = SingleClickRecognizer()
        f_open = extract_features(HandSample(1, "right", 0, True, open_hand()), 0.0)
        f_pinch = extract_features(HandSample(1, "right", 0, True, pinched_hand()), 0.0)
        self.assertGreaterEqual(rec.pinch_distance(f_open), rec.open_threshold)
        self.assertLessEqual(rec.pinch_distance(f_pinch), rec.close_threshold)

    def test_quick_tap_emits_exactly_one_click_on_release(self):
        d = Driver()
        d.feed(open_hand, 5)
        during = d.feed(pinched_hand, 4)            # ~0.13 s pinch
        self.assertTrue(all(p.phase == "candidate" for p in during))
        after = d.feed(open_hand, 5)
        clicks = completed(after)
        self.assertEqual(len(clicks), 1)
        self.assertEqual(clicks[0].gesture, "single_click")
        self.assertIsNotNone(after[0])               # click fires on the first open frame
        self.assertEqual(after[0].phase, "completed")

    def test_two_taps_give_two_clicks_after_cooldown(self):
        d = Driver()
        d.feed(open_hand, 5)
        clicks = []
        for _ in range(2):
            d.feed(pinched_hand, 4)
            clicks += completed(d.feed(open_hand, 10))  # 0.33 s > 0.15 s cooldown
        self.assertEqual(len(clicks), 2)

    def test_long_hold_is_not_a_click(self):
        d = Driver()
        d.feed(open_hand, 5)
        d.feed(pinched_hand, 30)                     # 1.0 s > max_pinch_s 0.6 s
        self.assertEqual(completed(d.feed(open_hand, 5)), [])

    def test_hand_appearing_already_pinched_does_not_click(self):
        d = Driver()
        d.feed(pinched_hand, 5)                      # closing edge never observed
        self.assertEqual(completed(d.feed(open_hand, 5)), [])

    def test_single_frame_flicker_is_ignored(self):
        d = Driver(SingleClickRecognizer(min_pinch_s=0.05))
        d.feed(open_hand, 5)
        d.feed(pinched_hand, 1)                      # one frame: release after ~0.033 s < 0.05 s
        self.assertEqual(completed(d.feed(open_hand, 5)), [])

    def test_fast_palm_motion_cancels_click_when_enabled(self):
        d = Driver(SingleClickRecognizer(max_palm_speed_mm_s=300))
        d.feed(open_hand, 5, move_mm_per_frame=20)   # 600 mm/s
        d.feed(pinched_hand, 4, move_mm_per_frame=20)
        self.assertEqual(completed(d.feed(open_hand, 5)), [])

    def test_reset_disarms(self):
        d = Driver()
        d.feed(open_hand, 5)
        d.feed(pinched_hand, 3)
        d.recognizer.reset()
        self.assertEqual(completed(d.feed(open_hand, 5)), [])

    def test_invalid_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            SingleClickRecognizer(close_threshold=0.5, open_threshold=0.4)
        with self.assertRaises(ValueError):
            SingleClickRecognizer(min_pinch_s=0.7, max_pinch_s=0.6)
        with self.assertRaises(ValueError):
            SingleClickRecognizer(cooldown_s=-1)


class SingleClickEngineTests(unittest.TestCase):
    def test_registered_with_existing_recognizers(self):
        self.assertIn(SingleClickRecognizer, RECOGNIZER_FACTORIES)
        self.assertEqual(len(RECOGNIZER_FACTORIES), 3)

    def test_engine_emits_one_event_per_tap(self):
        engine = build_gesture_engine()
        events = []
        frame_id, t = 0, 0.0
        for pose, n in [(open_hand, 5), (pinched_hand, 4), (open_hand, 10), (pinched_hand, 4), (open_hand, 5)]:
            for _ in range(n):
                result = engine.update(TrackingFrame(frame_id, t, (HandSample(1, "right", 0, True, pose()),)))
                events += [e for e in result.events if e.gesture == "single_click"]
                frame_id, t = frame_id + 1, t + DT
        self.assertEqual(len(events), 2)
        self.assertEqual({e.hand_id for e in events}, {1})
        self.assertEqual(len({e.event_id for e in events}), 2)


if __name__ == "__main__":
    unittest.main()
