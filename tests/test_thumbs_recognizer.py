"""Synthetic shared-engine checks; not an accuracy benchmark."""

import unittest
import numpy as np
from lib.gestures import GestureEngine, HandSample, TrackingFrame, ThumbConfig
from lib.gestures.registry import MAX_FRAME_GAP_S, build_gesture_engine
from lib.gestures.recognizers.thumbs import ThumbsRecognizer
from lib.gestures.features import extract_features, extract_hand_geometry
from lib.landmark_features.geometry import FINGER_CHAINS, extract_features as offline_geometry


def points(up=True, opened=False):
    p = np.zeros((21, 3))
    for x, (a, b, c, tip) in zip((30, 10, -10, -30), FINGER_CHAINS.values()):
        p[a] = (x, 60, 0)
        p[b] = p[a] + (0, 25, 0)
        p[c] = p[b] + ((0, 20, 0) if opened else (0, 0, -20))
        p[tip] = p[c] + ((0, 20, 0) if opened else (0, -20, 0))
    p[6], p[7], p[0], p[20] = (70, 20, 0), (70, 55, 0), (70, 90, 0), (0, 40, 0)
    if up:
        p = p @ np.diag([-1, -1, 1])
    return p + (0, 0, 500)


def hand(index=0, up=True, segment=0, p=None):
    return HandSample(index, "left" if index == 0 else "right", segment, True,
                      points(up) if p is None else p)


def frame(index, timestamp, *hands):
    return TrackingFrame(index, timestamp, hands)


class SharedThumbTests(unittest.TestCase):
    def test_down_fallback_without_projected_knuckle_reference(self):
        from lib.gestures.thumb_math import classify_thumb_pose
        def fallback_pose(q):
            p = points(up=False)
            p[6] = [150, 20, 500]
            direction = np.array([np.sqrt(1-q*q), -q, 0])
            p[7], p[0] = p[6]+35*direction, p[6]+70*direction
            return p
        for q, expected in ((-.56, "thumbs_down"), (-.54, "other"), (0., "other"), (.54, "other")):
            d = classify_thumb_pose(fallback_pose(q))
            self.assertIsNone(d["relative_down_angle_deg"])
            self.assertEqual(d["raw_label"], expected)
        p = fallback_pose(-.6)
        self.assertEqual(classify_thumb_pose(p)["direction_path"], "down_3d_fallback")
        rec = ThumbsRecognizer()
        self.assertEqual(rec.update(extract_features(hand(p=p), 0.)).phase, "candidate")
        self.assertEqual(rec.update(extract_features(hand(p=p), .12)).phase, "active")
        # A brief miss after activation is held for release_seconds (0.3 s), then released.
        self.assertEqual(rec.update(extract_features(hand(p=fallback_pose(-.54)), .18)).phase, "active")
        self.assertIsNone(rec.update(extract_features(hand(p=fallback_pose(-.54)), .45)))
        p[0] = p[9]
        self.assertEqual(classify_thumb_pose(p)["raw_label"], "other")

    def test_relative_knuckle_direction_projection(self):
        from lib.gestures.thumb_math import relative_down_direction, classify_thumb_pose
        p = points(up=False)
        # Turn fist's forward direction toward camera +X, then direct thumb
        # 45 degrees downward from it. Curl is unchanged by whole-hand rotation.
        rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        p = (p - [0, 0, 500]) @ rot + [0, 0, 500]
        p[[6, 7, 0], 1] += 120  # Keep thumb clear of index skeleton.
        v = np.array([1., 1., 0.]) / np.sqrt(2)
        p[7] = p[6] + 35*v
        p[0] = p[6] + 70*v
        self.assertAlmostEqual(relative_down_direction(p), -45)
        self.assertAlmostEqual(relative_down_direction(p * [-1, 1, 1]), -45)
        self.assertAlmostEqual(relative_down_direction(p * 3 + [200, -20, 60]), -45)
        # Use a milder down angle that fails the old 3D direction threshold.
        v = np.array([np.cos(np.radians(35)), np.sin(np.radians(35)), 0])
        p[7], p[0] = p[6] + 35*v, p[6] + 70*v
        d = classify_thumb_pose(p)
        self.assertTrue(d["relative_down_match"])
        self.assertEqual(d["raw_label"], "thumbs_down")
        p[0] = p[9]
        self.assertEqual(classify_thumb_pose(p)["raw_label"], "other")
        # Exactly alongside the knuckles and camera-up do not use new path.
        for v in ([1, 0, 0], [1, -1, 0]):
            p[0] = p[6] + 70*np.asarray(v)
            self.assertFalse(classify_thumb_pose(p)["relative_down_match"])
        self.assertIsNone(relative_down_direction(points(up=False)))

    def test_normalization_bent_thumb_and_index_contact(self):
        from lib.gestures.thumb_math import classify_thumb_pose
        p = points(up=False)
        p[0] += [25, -15, 0]  # Bent joint, thumb still separate from fist.
        d = classify_thumb_pose(p)
        self.assertLess(d["thumb_angle_deg"], 150)
        self.assertEqual(d["raw_label"], "thumbs_down")
        for altered in (p * 3 + [100, -50, 80], p * [-1, 1, 1]):
            other = classify_thumb_pose(altered)
            self.assertEqual(other["raw_label"], d["raw_label"])
            self.assertAlmostEqual(other["index_clearance"], d["index_clearance"])
        p[0] = p[9]
        self.assertFalse(classify_thumb_pose(p)["gates"]["thumb_index_clearance"])

    def test_direction_hysteresis_only_after_activation(self):
        p = points() - [0, 0, 500]
        # Proper rotation preserves shape but changes camera-relative direction.
        def tilted(q):
            angle = np.arccos(q)
            c, s = np.cos(angle), np.sin(angle)
            return p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) + [0, 0, 500]
        rec = ThumbsRecognizer()
        self.assertIsNone(rec.update(extract_features(hand(p=tilted(.65)), 0)))
        self.assertEqual(rec.update(extract_features(hand(), .1)).phase, "candidate")
        self.assertIsNone(rec.update(extract_features(hand(p=tilted(.65)), .15)))
        rec.update(extract_features(hand(), .2))
        self.assertEqual(rec.update(extract_features(hand(), .32)).phase, "active")
        self.assertEqual(rec.update(extract_features(hand(p=tilted(.65)), .36)).phase, "active")
        self.assertEqual(rec.update(extract_features(hand(p=tilted(.59)), .4)).phase, "active")  # grace
        self.assertEqual(rec.update(extract_features(hand(p=tilted(.65)), .44)).phase, "active")  # retained
        self.assertIsNone(rec.update(extract_features(hand(p=tilted(.59)), .8)))   # 0.36 s after last match
        self.assertIsNone(rec.update(extract_features(hand(p=tilted(.65)), .84)))  # fresh hold needs .70

    def test_proposal_contract_reset_and_input_immutability(self):
        recognizer = ThumbsRecognizer()
        features = extract_features(hand(), 1.0)
        before = features.landmarks_world_mm.copy()
        proposal = recognizer.update(features)
        self.assertEqual((proposal.gesture, proposal.kind, proposal.phase),
                         ("thumbs_up", "static", "candidate"))
        self.assertEqual(proposal.started_at_s, 1.0)
        self.assertEqual(proposal.score, 1.0)
        np.testing.assert_array_equal(features.landmarks_world_mm, before)
        self.assertFalse(features.landmarks_world_mm.flags.writeable)
        self.assertEqual(recognizer.update(extract_features(hand(), 1.12)).phase, "active")
        recognizer.reset()
        self.assertEqual(recognizer.update(extract_features(hand(), 1.18)).phase, "candidate")
        self.assertIsNone(recognizer.update(extract_features(hand(p=points(opened=True)), 1.24)))
        self.assertEqual(recognizer.update(extract_features(hand(), 1.30)).started_at_s, 1.30)

    def test_shared_geometry_matches_offline_contract(self):
        for up in (True, False):
            features = extract_features(hand(up=up), 1.0)
            self.assertEqual(extract_hand_geometry(features),
                             offline_geometry(features.landmarks_world_mm))

    def test_irregular_intervals_and_invalid_hand_restart_hold(self):
        engine = build_gesture_engine()
        for i, timestamp in enumerate((0.0, .02, .09)):
            self.assertEqual(engine.update(frame(i, timestamp, hand())).states, ())
        self.assertEqual(len(engine.update(frame(3, .13, hand())).states), 1)
        invalid = HandSample(0, "left", 0, False, None)
        self.assertEqual(engine.update(frame(4, .15, invalid)).states, ())
        self.assertEqual(engine.update(frame(5, .20, hand())).states, ())
        self.assertEqual(len(engine.update(frame(6, .32, hand())).states), 1)

    def test_sideways_thumb_is_not_up_or_down(self):
        p = points() - (0, 0, 500)
        p = p @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        p += (0, 0, 500)
        engine = build_gesture_engine()
        for i, timestamp in enumerate((0.0, .12, .24)):
            self.assertEqual(engine.update(frame(i, timestamp, hand(p=p))).states, ())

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
        # A gap just beyond the registry's frame-gap limit counts as lost tracking.
        for segment, timestamp in ((1, .18), (0, .12 + MAX_FRAME_GAP_S + .05)):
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


def loose(names, up=True):
    """Thumbs pose with the given fingers straightened."""
    p, opened = points(up), points(up, opened=True)
    for name in names:
        p[list(FINGER_CHAINS[name])] = opened[list(FINGER_CHAINS[name])]
    return p


class RealtimeRelaxationTests(unittest.TestCase):
    def test_one_loose_finger_is_tolerated(self):
        from lib.gestures.thumb_math import classify_thumb_pose
        for name in ("index", "middle", "ring", "pinky"):
            with self.subTest(name=name):
                self.assertEqual(classify_thumb_pose(loose([name], up=False))["raw_label"], "thumbs_down")
                self.assertEqual(classify_thumb_pose(loose([name]))["raw_label"], "thumbs_up")

    def test_two_straight_fingers_and_open_hand_rejected(self):
        # Up to two loose fingers are tolerated, but two fully straight fingers drop the
        # mean curl below min_mean_finger_curl, so number-like poses never become thumbs.
        from lib.gestures.thumb_math import classify_thumb_pose
        self.assertEqual(classify_thumb_pose(loose(["middle", "pinky"], up=False))["raw_label"], "other")
        self.assertEqual(classify_thumb_pose(points(up=False, opened=True))["raw_label"], "other")

    def test_offline_baseline_config_unchanged(self):
        from lib.gestures.thumb_math import REALTIME_THUMB_CONFIG, classify_thumb_pose
        base = ThumbConfig()
        self.assertEqual((base.min_finger_curl, base.max_finger_extension, base.max_uncurled_fingers,
                          base.release_seconds), (0.35, 0.80, 0, 0.0))
        self.assertEqual(classify_thumb_pose(loose(["pinky"], up=False), config=base)["raw_label"], "other")
        self.assertEqual(ThumbsRecognizer().config, REALTIME_THUMB_CONFIG)

    def test_open_hand_releases_immediately_despite_grace(self):
        rec = ThumbsRecognizer()
        rec.update(extract_features(hand(up=False), 0.))
        self.assertEqual(rec.update(extract_features(hand(up=False), .15)).phase, "active")
        self.assertIsNone(rec.update(extract_features(hand(p=points(up=False, opened=True)), .2)))

    def test_new_config_validation(self):
        for bad in (dict(max_uncurled_fingers=4), dict(min_mean_finger_curl=1.5), dict(release_seconds=-1)):
            with self.subTest(**bad), self.assertRaises(ValueError):
                ThumbConfig(**bad)


if __name__ == "__main__":
    unittest.main()
