"""
Tests for the gesture number_1/2/3 recognizer. Synthetic data only, no camera.

Synthetic coordinates check the maths and the interface contract & are not
a recognition-accuracy result.

Run from the repository root:
    python -m unittest tests.test_number_gesture -v
"""

import ast
from pathlib import Path
import unittest

import numpy as np

from lib.gestures.recognizers.finger_geometry import (FINGER_CHAINS, LANDMARK_INDEX, THUMB_CHAIN,
                                       all_finger_features, angle, check_landmarks,
                                       finger_features, palm_width, thumb_features,
                                       unit)

REPO = Path(__file__).resolve().parents[1]


def umetrack_landmark_names():
    """Read the LANDMARK enum order from lib/common/hand.py WITHOUT importing it
    (importing it needs PyTorch, which the gesture maths does not)."""
    tree = ast.parse((REPO / "lib" / "common" / "hand.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "LANDMARK":
            return [stmt.targets[0].id for stmt in node.body if isinstance(stmt, ast.Assign)]
    raise AssertionError("LANDMARK enum not found in hand.py")


class Step1LandmarkOrder(unittest.TestCase):
    def test_indices_are_0_to_20_with_no_duplicates(self):
        self.assertEqual(sorted(LANDMARK_INDEX.values()), list(range(21)))

    def test_order_matches_umetrack_hand_py(self):
        names = umetrack_landmark_names()
        self.assertEqual(len(names), 21)
        # Map our short names to the words used in hand.py's enum names.
        words = {"tip": "FINGERTIP", "mcp": "PROXIMAL", "pip": "INTERMEDIATE",
                 "dip": "DISTAL", "intermediate": "INTERMEDIATE", "distal": "DISTAL"}
        for ours, idx in LANDMARK_INDEX.items():
            theirs = names[idx]
            if ours == "wrist":
                self.assertEqual(theirs, "WRIST_JOINT")
            elif ours == "palm_center":
                self.assertEqual(theirs, "PALM_CENTER")
            else:
                finger, part = ours.split("_")
                self.assertTrue(theirs.startswith(finger.upper()), (ours, theirs))
                self.assertIn(words[part], theirs, (ours, theirs))

    def test_chains_run_knuckle_to_tip(self):
        self.assertEqual(FINGER_CHAINS["index"], (8, 9, 10, 1))
        self.assertEqual(FINGER_CHAINS["pinky"], (17, 18, 19, 4))
        self.assertEqual(THUMB_CHAIN, (6, 7, 0))


class Step2Angle(unittest.TestCase):
    def test_known_angles(self):
        b = (0, 0, 0)
        self.assertAlmostEqual(angle((1, 0, 0), b, (-1, 0, 0)), 180)  # straight
        self.assertAlmostEqual(angle((1, 0, 0), b, (0, 1, 0)), 90)    # right angle
        self.assertAlmostEqual(angle((1, 0, 0), b, (1, 1, 0)), 45)
        self.assertAlmostEqual(angle((1, 0, 0), b, (1, 0, 0)), 0)     # folded back

    def test_bone_length_does_not_matter(self):
        self.assertAlmostEqual(angle((5, 0, 0), (0, 0, 0), (0, 0.2, 0)), 90)

    def test_position_and_rotation_do_not_matter(self):
        a, b, c = np.array([10, 0, 0]), np.array([0, 0, 0]), np.array([7, 7, 0])
        t = np.array([120.0, -40.0, 600.0])
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # 90 deg about z
        self.assertAlmostEqual(angle(a + t, b + t, c + t), 45)
        self.assertAlmostEqual(angle(r @ a, r @ b, r @ c), 45)

    def test_rounding_cannot_produce_nan(self):
        self.assertAlmostEqual(angle((1e-3, 0, 0), (0, 0, 0), (-1e6, 1e-12, 0)), 180, places=5)

    def test_bad_input_raises(self):
        with self.assertRaises(ValueError):
            angle((0, 0, 0), (0, 0, 0), (1, 0, 0))   # zero-length bone
        with self.assertRaises(ValueError):
            unit((np.nan, 0, 0))


# --- Synthetic hand for step 3+ ---------------------------------------------
S = np.sqrt(0.5)
# Bone directions (MCP->PIP, PIP->DIP, DIP->TIP) for each finger shape.
SHAPES = {
    "extended": [(0, 1, 0), (0, 1, 0), (0, 1, 0)],    # 180 deg at PIP and DIP
    "half": [(0, 1, 0), (0, S, -S), (0, 0, -1)],      # 135 deg at PIP and DIP
    "curled": [(0, 1, 0), (0, 0, -1), (0, -1, 0)],    # 90 deg at PIP and DIP
    # 142.5 deg at PIP and DIP -> curl ~0.21, inside the ambiguous gap (0.18-0.25)
    "slight": [(0, 1, 0), (0, np.cos(np.radians(37.5)), -np.sin(np.radians(37.5))),
               (0, np.cos(np.radians(75)), -np.sin(np.radians(75)))],
}
BONE_LENGTHS = (25, 20, 20)  # mm, roughly a real finger


# Thumb shapes: points for (intermediate, distal, tip).
THUMBS = {
    "extended": [(40, 20, 0), (40, 55, 0), (40, 90, 0)],  # straight, pointing away
    "tucked": [(35, 15, 0), (35, 30, 0), (35, 45, 0)],    # straight but beside the palm
    "bent": [(40, 20, 0), (40, 50, 0), (10, 50, 0)],      # 90 deg, tip over the palm
}


def synthetic_hand(index="extended", middle="extended", ring="extended", pinky="extended",
                   thumb="extended"):
    """21x3 hand in UmeTrack order (mm). Wrist at origin, fingers point +y.
    Palm width (index knuckle to pinky knuckle) is 60 mm; palm centre is (0, 40, 0)."""
    points = np.zeros((21, 3))
    shapes = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}
    for x, (name, (mcp, pip, dip, tip)) in zip((30, 10, -10, -30), FINGER_CHAINS.items()):
        points[mcp] = (x, 60, 0)
        for joint, direction, length, prev in zip(
                (pip, dip, tip), SHAPES[shapes[name]], BONE_LENGTHS, (mcp, pip, dip)):
            points[joint] = points[prev] + np.array(direction) * length
    points[6], points[7], points[0] = THUMBS[thumb]
    points[20] = (0, 40, 0)                                                  # palm centre
    return points


class Step3FingerFeatures(unittest.TestCase):
    def test_straight_finger(self):
        f = finger_features(synthetic_hand(), "index")
        self.assertAlmostEqual(f["pip_angle_deg"], 180)
        self.assertAlmostEqual(f["dip_angle_deg"], 180)
        self.assertAlmostEqual(f["curl"], 0.0)
        self.assertAlmostEqual(f["extension_ratio"], 1.0)

    def test_half_bent_finger(self):
        f = finger_features(synthetic_hand(index="half"), "index")
        self.assertAlmostEqual(f["pip_angle_deg"], 135)
        self.assertAlmostEqual(f["curl"], 0.25)
        self.assertLess(f["extension_ratio"], 0.95)

    def test_curled_finger(self):
        f = finger_features(synthetic_hand(index="curled"), "index")
        self.assertAlmostEqual(f["pip_angle_deg"], 90)
        self.assertAlmostEqual(f["dip_angle_deg"], 90)
        self.assertAlmostEqual(f["curl"], 0.5)
        # Tip ends 20 mm below and 5 mm above the knuckle: sqrt(5^2+20^2)/65
        self.assertAlmostEqual(f["extension_ratio"], np.hypot(5, 20) / 65)

    def test_curl_increases_as_finger_bends(self):
        curls = [finger_features(synthetic_hand(index=s), "index")["curl"]
                 for s in ("extended", "half", "curled")]
        ratios = [finger_features(synthetic_hand(index=s), "index")["extension_ratio"]
                  for s in ("extended", "half", "curled")]
        self.assertEqual(curls, sorted(curls))
        self.assertEqual(ratios, sorted(ratios, reverse=True))

    def test_each_finger_is_measured_separately(self):
        feats = all_finger_features(synthetic_hand(middle="curled"))
        self.assertEqual(set(feats), {"index", "middle", "ring", "pinky"})
        self.assertAlmostEqual(feats["index"]["curl"], 0.0)
        self.assertAlmostEqual(feats["middle"]["curl"], 0.5)
        self.assertAlmostEqual(feats["ring"]["curl"], 0.0)

    def test_size_position_and_rotation_do_not_matter(self):
        hand = synthetic_hand(index="half")
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        base = finger_features(hand, "index")
        for moved in (hand * 1.8, hand + [200, -50, 700], hand @ r.T):
            f = finger_features(moved, "index")
            self.assertAlmostEqual(f["curl"], base["curl"])
            self.assertAlmostEqual(f["extension_ratio"], base["extension_ratio"])

    def test_bad_landmarks_raise(self):
        with self.assertRaises(ValueError):
            check_landmarks(np.zeros((20, 3)))
        bad = synthetic_hand()
        bad[1] = np.nan
        with self.assertRaises(ValueError):
            finger_features(bad, "index")


class Step4Thumb(unittest.TestCase):
    def test_palm_width(self):
        self.assertAlmostEqual(palm_width(synthetic_hand()), 60)

    def test_extended_thumb(self):
        f = thumb_features(synthetic_hand(thumb="extended"))
        self.assertAlmostEqual(f["thumb_angle_deg"], 180)
        self.assertAlmostEqual(f["thumb_palm_distance"], np.hypot(40, 50) / 60)   # ~1.07
        self.assertAlmostEqual(f["thumb_index_distance"], np.hypot(10, 30) / 60)  # ~0.53

    def test_tucked_thumb_is_straight_but_close(self):
        f = thumb_features(synthetic_hand(thumb="tucked"))
        self.assertAlmostEqual(f["thumb_angle_deg"], 180)                         # angle alone can't tell
        self.assertAlmostEqual(f["thumb_palm_distance"], np.hypot(35, 5) / 60)    # ~0.59

    def test_bent_thumb(self):
        f = thumb_features(synthetic_hand(thumb="bent"))
        self.assertAlmostEqual(f["thumb_angle_deg"], 90)
        self.assertAlmostEqual(f["thumb_palm_distance"], np.hypot(10, 10) / 60)   # ~0.24

    def test_distance_separates_extended_from_tucked(self):
        d = {t: thumb_features(synthetic_hand(thumb=t))["thumb_palm_distance"]
             for t in ("extended", "tucked", "bent")}
        self.assertGreater(d["extended"], d["tucked"])
        self.assertGreater(d["tucked"], d["bent"])

    def test_size_position_and_rotation_do_not_matter(self):
        hand = synthetic_hand(thumb="tucked")
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        base = thumb_features(hand)
        for moved in (hand * 0.7, hand + [-80, 30, 450], hand @ r.T, hand * [-1, 1, 1]):
            f = thumb_features(moved)
            for key in base:
                self.assertAlmostEqual(f[key], base[key])

    def test_zero_palm_width_raises(self):
        hand = synthetic_hand()
        hand[17] = hand[8]  # pinky knuckle on top of index knuckle
        with self.assertRaises(ValueError):
            palm_width(hand)


class WorksWithTeamInterface(unittest.TestCase):
    """The geometry must accept the HandFeatures the GestureEngine produces."""

    def test_same_result_from_raw_and_normalized_landmarks(self):
        from lib.gestures.features import extract_features
        from lib.gestures.schema import HandSample

        hand = synthetic_hand(middle="curled", thumb="tucked") + [0, 0, 500]
        features = extract_features(HandSample(0, "left", 0, True, hand), timestamp_s=1.0)
        raw = all_finger_features(features.landmarks_world_mm)
        norm = all_finger_features(features.landmarks_normalized)
        for finger in raw:
            self.assertAlmostEqual(raw[finger]["curl"], norm[finger]["curl"])
        self.assertAlmostEqual(raw["middle"]["curl"], 0.5)
        self.assertAlmostEqual(thumb_features(features.landmarks_world_mm)["thumb_palm_distance"],
                               thumb_features(features.landmarks_normalized)["thumb_palm_distance"])

    def test_read_only_arrays_are_not_modified(self):
        hand = synthetic_hand()
        hand.setflags(write=False)  # engine arrays are read-only; must not raise
        all_finger_features(hand)
        thumb_features(hand)


# --- Step 5: rules ------------------------------------------------------------
from lib.gestures.recognizers.number import (AMBIGUOUS, NumberConfig,  # noqa: E402
                                              classify_number)

E, C = "extended", "curled"


def number_of(**shape):
    """Build a synthetic hand from finger shapes and return the rule's gesture."""
    return classify_number(synthetic_hand(**shape))["gesture"]


class Step5Rules(unittest.TestCase):
    def test_slight_bend_is_in_the_ambiguous_gap(self):
        curl = finger_features(synthetic_hand(index="slight"), "index")["curl"]
        cfg = NumberConfig()
        self.assertGreater(curl, cfg.max_extended_curl)
        self.assertLess(curl, cfg.min_curled_curl)

    def test_real_folded_finger_values_count_as_curled(self):
        # Typical folded finger from webcam session 1: curl ~0.30, ratio ~0.68
        from lib.gestures.recognizers.number import CURLED, finger_state
        self.assertEqual(finger_state(0.30, 0.68, NumberConfig()), CURLED)

    def test_one_two_three(self):
        self.assertEqual(number_of(index=E, middle=C, ring=C, pinky=C, thumb="tucked"), "number_1")
        self.assertEqual(number_of(index=E, middle=E, ring=C, pinky=C, thumb="tucked"), "number_2")
        self.assertEqual(number_of(index=E, middle=E, ring=E, pinky=C, thumb="tucked"), "number_3")

    def test_bent_thumb_counts_as_in(self):
        self.assertEqual(number_of(index=E, middle=C, ring=C, pinky=C, thumb="bent"), "number_1")

    def test_thumb_index_middle_three(self):
        hand = dict(index=E, middle=E, ring=C, pinky=C, thumb="extended")
        # Off by default: a "2" whose hidden thumb is misread as out must never become "3".
        self.assertEqual(number_of(**hand), "number_2")
        variant = classify_number(synthetic_hand(**hand), NumberConfig(allow_thumb_three=True))
        self.assertEqual(variant["gesture"], "number_3")

    def test_thumb_out_does_not_block_one_and_two(self):
        # From the back of the hand a tucked thumb is usually misread as out, so by default
        # the thumb is ignored for 1 and 2 ("L" / gun shape therefore also reads as 1).
        self.assertEqual(number_of(index=E, middle=C, ring=C, pinky=C, thumb="extended"), "number_1")
        self.assertEqual(number_of(index=E, middle=E, ring=C, pinky=C, thumb="extended"), "number_2")

    def test_old_thumb_rule_still_available(self):
        old = NumberConfig(thumb_blocks_one_two=True)
        for hand in (dict(index=E, middle=C, ring=C, pinky=C, thumb="extended"),
                     dict(index=E, middle=E, ring=C, pinky=C, thumb="extended")):
            r = classify_number(synthetic_hand(**hand), old)
            self.assertIsNone(r["gesture"])
            self.assertEqual(r["reason"], "thumb_out_no_match")
        with self.assertRaises(ValueError):
            NumberConfig(thumb_blocks_one_two="no")

    def test_three_with_partly_curled_pinky(self):
        # With the ring finger up the tracker rarely sees the pinky fully curl.
        r = classify_number(synthetic_hand(index=E, middle=E, ring=E, pinky="slight", thumb="tucked"))
        self.assertEqual((r["gesture"], r["reason"]), ("number_3", "three_relaxed_pinky"))
        # Not when the thumb is far out: that is an open hand, not a 3.
        self.assertIsNone(number_of(index=E, middle=E, ring=E, pinky="slight", thumb="extended"))
        # Not when the relaxed rule is switched off.
        off = NumberConfig(number3_min_pinky_curl=10.0)
        self.assertIsNone(classify_number(synthetic_hand(index=E, middle=E, ring=E, pinky="slight",
                                                         thumb="tucked"), off)["gesture"])

    def test_other_poses_give_none(self):
        self.assertIsNone(number_of(index=C, middle=C, ring=C, pinky=C, thumb="tucked"))   # fist
        self.assertIsNone(number_of(index=E, middle=E, ring=E, pinky=E, thumb="extended"))  # open palm
        self.assertIsNone(number_of(index=E, middle=E, ring=E, pinky=E, thumb="tucked"))    # four
        self.assertIsNone(number_of(index=C, middle=E, ring=C, pinky=C, thumb="tucked"))    # middle only
        self.assertIsNone(number_of(index=C, middle=C, ring=C, pinky=C, thumb="extended"))  # thumbs-up shape

    def test_half_bent_finger_is_ambiguous(self):
        r = classify_number(synthetic_hand(index=E, middle="slight", ring=C, pinky=C, thumb="tucked"))
        self.assertIsNone(r["gesture"])
        self.assertEqual(r["finger_states"]["middle"], AMBIGUOUS)
        self.assertIn("middle", r["reason"])

    def test_rotation_mirror_and_size_do_not_matter(self):
        hand = synthetic_hand(index=E, middle=E, ring=C, pinky=C, thumb="tucked")
        r = np.array([[np.cos(1.1), -np.sin(1.1), 0], [np.sin(1.1), np.cos(1.1), 0], [0, 0, 1]])
        for moved in (hand @ r.T, hand * [-1, 1, 1], hand * 2.2 + [50, 50, 500]):
            self.assertEqual(classify_number(moved)["gesture"], "number_2")

    def test_config_rejects_overlapping_thresholds(self):
        with self.assertRaises(ValueError):
            NumberConfig(max_extended_curl=0.4)       # overlaps min_curled_curl=0.25
        with self.assertRaises(ValueError):
            NumberConfig(allow_thumb_three="yes")


# --- Step 6: recognizer inside the team's GestureEngine -----------------------
from lib.gestures.engine import GestureEngine  # noqa: E402
from lib.gestures.recognizers.number import NumberRecognizer  # noqa: E402
from lib.gestures.schema import HandSample, TrackingFrame  # noqa: E402

POSES = {
    "one": dict(index=E, middle=C, ring=C, pinky=C, thumb="tucked"),
    "two": dict(index=E, middle=E, ring=C, pinky=C, thumb="tucked"),
    "three": dict(index=E, middle=E, ring=E, pinky=C, thumb="tucked"),
    "relaxed_three": dict(index=E, middle=E, ring=E, pinky="slight", thumb="tucked"),
    "fist": dict(index=C, middle=C, ring=C, pinky=C, thumb="tucked"),
    "wobbly_two": dict(index=E, middle="slight", ring=C, pinky=C, thumb="tucked"),
}


def hand_sample(pose, hand_id=0, segment=0, offset_x=0.0):
    points = synthetic_hand(**POSES[pose]) + [offset_x, 0, 500]   # 50 cm in front of camera
    return HandSample(hand_id, "left" if hand_id == 0 else "right", segment, True, points)


class Runner:
    """Feeds frames to a fresh engine with only the number recognizer registered."""

    def __init__(self):
        self.engine = GestureEngine((NumberRecognizer,))
        self.frame_id = 0

    def step(self, t, *hands):
        self.frame_id += 1
        result = self.engine.update(TrackingFrame(self.frame_id, t, hands))
        return {s.hand_id: s.gesture for s in result.states}, result

    def hold(self, pose, start, stop, dt=0.05):
        """Show one pose from start to stop; return the last frame's states."""
        states = {}
        for t in np.arange(start, stop + 1e-9, dt):
            states, _ = self.step(round(float(t), 6), hand_sample(pose))
        return states


class Step6Recognizer(unittest.TestCase):
    def test_needs_hold_time_before_active(self):
        run = Runner()
        self.assertEqual(run.step(0.00, hand_sample("two"))[0], {})   # candidate only
        self.assertEqual(run.step(0.10, hand_sample("two"))[0], {})   # 0.10 s < 0.15 s
        states, result = run.step(0.20, hand_sample("two"))
        self.assertEqual(states, {0: "number_2"})
        self.assertEqual(result.states[0].since_s, 0.0)               # hold start time

    def test_stays_active_every_frame_while_held(self):
        run = Runner()
        run.hold("three", 0.0, 0.2)
        for t in (0.25, 0.30, 0.35, 0.40):
            self.assertEqual(run.step(t, hand_sample("three"))[0], {0: "number_3"})

    def test_changing_number_restarts_hold(self):
        run = Runner()
        self.assertEqual(run.hold("one", 0.0, 0.3), {0: "number_1"})
        self.assertEqual(run.step(0.35, hand_sample("two"))[0], {})   # new candidate
        self.assertEqual(run.hold("two", 0.40, 0.55), {0: "number_2"})

    def test_clear_release_drops_immediately(self):
        run = Runner()
        run.hold("one", 0.0, 0.3)
        self.assertEqual(run.step(0.35, hand_sample("fist"))[0], {})

    def test_short_ambiguity_is_tolerated_long_is_not(self):
        run = Runner()
        run.hold("two", 0.0, 0.3)
        # last clear match at 0.30 s; release_s = 0.10 s
        self.assertEqual(run.step(0.34, hand_sample("wobbly_two"))[0], {0: "number_2"})  # 0.04 s
        self.assertEqual(run.step(0.38, hand_sample("wobbly_two"))[0], {0: "number_2"})  # 0.08 s
        self.assertEqual(run.step(0.45, hand_sample("wobbly_two"))[0], {})               # 0.15 s

    def test_ambiguity_before_confirmation_is_not_tolerated(self):
        run = Runner()
        run.step(0.00, hand_sample("two"))
        run.step(0.05, hand_sample("wobbly_two"))                      # breaks the hold
        self.assertEqual(run.step(0.10, hand_sample("two"))[0], {})    # timer restarted
        self.assertEqual(run.hold("two", 0.15, 0.25), {0: "number_2"})

    def test_hand_lost_resets_hold(self):
        run = Runner()
        run.hold("one", 0.0, 0.3)
        self.assertEqual(run.step(0.35)[0], {})                        # no hands in frame
        self.assertEqual(run.step(0.40, hand_sample("one"))[0], {})    # must hold again
        self.assertEqual(run.hold("one", 0.45, 0.55), {0: "number_1"})

    def test_two_hands_are_independent(self):
        run = Runner()
        for t in (0.0, 0.1, 0.2):
            states, _ = run.step(t, hand_sample("one", hand_id=0), hand_sample("three", hand_id=1))
        self.assertEqual(states, {0: "number_1", 1: "number_3"})

    def test_uses_seconds_not_frame_count(self):
        run = Runner()
        run.step(0.00, hand_sample("two"))
        self.assertEqual(run.step(0.16, hand_sample("two"))[0], {0: "number_2"})  # 2 frames enough
        run2 = Runner()
        for t in (0.00, 0.03, 0.06, 0.09, 0.12):                                  # 5 frames not enough
            states, _ = run2.step(t, hand_sample("two"))
        self.assertEqual(states, {})

    def test_result_serializes_to_json(self):
        import json
        run = Runner()
        run.hold("two", 0.0, 0.2)
        _, result = run.step(0.25, hand_sample("two"))
        data = json.loads(json.dumps(result.to_jsonable()))
        self.assertEqual(data["states"][0]["gesture"], "number_2")

    def test_bad_timing_parameters_rejected(self):
        with self.assertRaises(ValueError):
            NumberRecognizer(hold_s=-0.1)
        with self.assertRaises(ValueError):
            NumberRecognizer(release_s=float("nan"))


# --- Step 7: registered in the team registry ----------------------------------
class Step7Registry(unittest.TestCase):
    def test_number_recognizer_is_registered_as_a_factory(self):
        from lib.gestures.registry import RECOGNIZER_FACTORIES
        self.assertIn(NumberRecognizer, RECOGNIZER_FACTORIES)   # the class, not an instance

    def test_registry_engine_recognizes_a_number(self):
        from lib.gestures.registry import build_gesture_engine
        engine = build_gesture_engine()
        for frame_id, t in enumerate((0.0, 0.1, 0.2), start=1):
            result = engine.update(TrackingFrame(frame_id, t, (hand_sample("three"),)))
        self.assertEqual([s.gesture for s in result.states], ["number_3"])


class RelaxedThreeMotionGate(unittest.TestCase):
    """The relaxed-pinky 3 must not fire on a moving open hand (swipes zoomed out)."""

    def run_pose(self, pose, speed_mm_s):
        engine, states = GestureEngine((NumberRecognizer,)), {}
        for i in range(12):
            t = i * 0.05
            sample = hand_sample(pose, offset_x=speed_mm_s * t)
            states = {s.hand_id: s.gesture for s in engine.update(TrackingFrame(i + 1, t, (sample,))).states}
        return states

    def test_relaxed_three_when_still(self):
        self.assertEqual(self.run_pose("relaxed_three", 0), {0: "number_3"})

    def test_relaxed_three_ignored_while_moving(self):
        self.assertEqual(self.run_pose("relaxed_three", 400), {})

    def test_clear_three_still_works_while_moving(self):
        self.assertEqual(self.run_pose("three", 400), {0: "number_3"})

    def test_speed_limit_is_configurable(self):
        with self.assertRaises(ValueError):
            NumberConfig(number3_relaxed_max_palm_speed_mm_s=float("nan"))


if __name__ == "__main__":
    unittest.main()
