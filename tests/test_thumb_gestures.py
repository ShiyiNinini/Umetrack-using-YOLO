"""Geometry/adapter tests with synthetic poses, not an accuracy benchmark."""

import ast
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from lib.landmark_features import FINGER_CHAINS, LANDMARK_INDEX, extract_features
from lib.landmark_features.geometry import angle
from lib.gestures import GesturePipeline, ThumbConfig, classify_features


def pose(curled=True):
    p = np.zeros((21, 3), dtype=float)
    for x, (a, b, c, tip) in zip((30, 10, -10, -30), FINGER_CHAINS.values()):
        p[a] = (x, 60, 0)
        p[b] = p[a] + (0, 25, 0)
        p[c] = p[b] + ((0, 0, -20) if curled else (0, 20, 0))
        p[tip] = p[c] + ((0, -20, 0) if curled else (0, 20, 0))
    p[6], p[7], p[0] = (40, 20, 0), (40, 55, 0), (40, 90, 0)
    p[20] = (0, 40, 0)
    return p


def record(frame=0, p=None, hand="0", **flags):
    item = {"tracked": True, "lifecycle": "tracking", "suspect": False,
            "pose_health_reason": "ok", "landmarks": (pose() if p is None else p).tolist()}
    item.update(flags)
    return {"frame_index": frame, "diagnostics": {"hands": {hand: item}}}


def classify(p, up=(0, 1, 0)):
    return classify_features(extract_features(p), up)


class GeometryTests(unittest.TestCase):
    def test_known_angles_and_curl(self):
        f = extract_features(pose())["scalars"]
        self.assertAlmostEqual(f["index_pip_angle_deg"], 90)
        self.assertAlmostEqual(f["index_dip_angle_deg"], 90)
        self.assertAlmostEqual(f["index_curl"], .5)
        self.assertAlmostEqual(f["thumb_angle_deg"], 180)
        self.assertAlmostEqual(f["thumb_extension_ratio"], 1)
        self.assertAlmostEqual(extract_features(pose(False))["scalars"]["index_curl"], 0)

    def test_up_down_sideways_and_mirrored_hand(self):
        self.assertEqual(classify(pose())["raw_label"], "thumbs_up")
        down = pose() @ np.diag([-1, -1, 1])
        self.assertEqual(classify(down)["raw_label"], "thumbs_down")
        sideways = pose() @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.assertEqual(classify(sideways)["raw_label"], "other")
        self.assertEqual(classify(pose() * [-1, 1, 1])["raw_label"], "thumbs_up")

    def test_open_palm_and_pointing_are_rejected(self):
        self.assertEqual(classify(pose(False))["raw_label"], "other")
        p = pose()
        p[list(FINGER_CHAINS["index"])] = pose(False)[list(FINGER_CHAINS["index"])]
        self.assertEqual(classify(p)["raw_label"], "other")

    def test_tucked_bent_and_pinched_thumb_are_rejected(self):
        tucked = pose()
        tucked[6], tucked[7], tucked[0] = (35, 15, 0), (35, 30, 0), (35, 45, 0)
        self.assertFalse(classify(tucked)["gates"]["thumb_away_from_palm"])
        bent = pose()
        bent[0] = bent[7] + [30, 0, 0]
        self.assertFalse(classify(bent)["gates"]["thumb_straight"])
        pinched = pose()
        pinched[0] = pinched[1]
        self.assertFalse(classify(pinched)["gates"]["thumb_away_from_index"])

    def test_translation_scale_and_rotation_properties(self):
        p = pose()
        transformed = p * 2.7 + [100, -300, 650]
        f, g = extract_features(p), extract_features(transformed)
        np.testing.assert_allclose(f["landmarks_local_normalized"], g["landmarks_local_normalized"], atol=1e-12)
        for key in f["scalars"]:
            expected = f["scalars"][key] * (2.7 if key == "palm_scale_mm" else 1)
            self.assertAlmostEqual(expected, g["scalars"][key])
        rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        rotated = extract_features(p @ rotation.T)
        np.testing.assert_allclose(f["landmarks_local_normalized"], rotated["landmarks_local_normalized"], atol=1e-12)
        self.assertEqual(classify(p @ rotation.T, rotation @ [0, 1, 0])["raw_label"], "thumbs_up")
        self.assertEqual(classify(p @ rotation.T)["raw_label"], "other")
        np.testing.assert_allclose(g["landmarks_world_mm"], transformed)

    def test_invalid_arrays_and_degenerate_geometry(self):
        bad = pose(); bad[0, 0] = np.nan
        zero_bone = pose(); zero_bone[9] = zero_bone[8]
        zero_palm = pose(); zero_palm[8] = zero_palm[17]
        collinear = pose(); collinear[11] = [10, 0, 0]
        for p in (None, "bad", np.zeros((21, 2)), bad, zero_bone, zero_palm, collinear):
            with self.subTest(p=str(p)[:30]), self.assertRaises(ValueError):
                extract_features(p)

    def test_angle_numerical_boundary(self):
        self.assertAlmostEqual(angle(np.array([-1., 0, 0]), np.zeros(3), np.array([2., 0, 0])), np.pi)

    def test_mapping_matches_upstream_enum_when_available(self):
        source = Path(__file__).resolve().parents[1] / "lib/common/hand.py"
        if not source.exists():
            self.skipTest("Upstream source only available when installed in repository")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        enum = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LANDMARK")
        actual = [n.targets[0].id for n in enum.body if isinstance(n, ast.Assign)]
        expected = ["THUMB_FINGERTIP", "INDEX_FINGER_FINGERTIP", "MIDDLE_FINGER_FINGERTIP",
                    "RING_FINGER_FINGERTIP", "PINKY_FINGER_FINGERTIP", "WRIST_JOINT",
                    "THUMB_INTERMEDIATE_FRAME", "THUMB_DISTAL_FRAME",
                    "INDEX_PROXIMAL_FRAME", "INDEX_INTERMEDIATE_FRAME", "INDEX_DISTAL_FRAME",
                    "MIDDLE_PROXIMAL_FRAME", "MIDDLE_INTERMEDIATE_FRAME", "MIDDLE_DISTAL_FRAME",
                    "RING_PROXIMAL_FRAME", "RING_INTERMEDIATE_FRAME", "RING_DISTAL_FRAME",
                    "PINKY_PROXIMAL_FRAME", "PINKY_INTERMEDIATE_FRAME", "PINKY_DISTAL_FRAME", "PALM_CENTER"]
        self.assertEqual(actual, expected)
        self.assertEqual(list(LANDMARK_INDEX.values()), list(range(21)))


class PipelineTests(unittest.TestCase):
    def pipeline(self, **kwargs):
        return GesturePipeline([0, 1, 0], coordinate_frame="synthetic_y_up", config=ThumbConfig(**kwargs))

    def test_hold_and_independent_hands(self):
        pipe = self.pipeline()
        for frame, t in enumerate((0, .06, .12)):
            r = record(frame)
            if frame == 2:
                r["diagnostics"]["hands"]["1"] = record(p=pose() @ np.diag([-1, -1, 1]))["diagnostics"]["hands"]["0"]
            rows = pipe.process_record(r, timestamp=t)
            self.assertEqual(rows[0]["label"], "thumbs_up" if frame == 2 else "other")
        self.assertEqual(rows[1]["raw_label"], "thumbs_down")
        self.assertEqual(rows[1]["label"], "other")

    def test_absence_recovery_suspect_and_bad_geometry_clear_state(self):
        invalid_records = [record(3, tracked=False), record(3, lifecycle="recovering"),
                           record(3, suspect=True), record(3, landmarks=None),
                           {"frame_index": 3, "diagnostics": {"hands": {}}}]
        for invalid in invalid_records:
            pipe = self.pipeline()
            for frame in range(3):
                pipe.process_record(record(frame), timestamp=frame * .06)
            result = pipe.process_record(invalid, timestamp=.18)[0]
            self.assertEqual(result["label"], "invalid")
            self.assertFalse(result["valid"])
            self.assertEqual(pipe.process_record(record(4), timestamp=.24)[0]["label"], "other")

    def test_discontinuities_restart_hold(self):
        for next_frame, timestamp, expected in [(4, .18, "frame_discontinuity"),
                                               (3, .5, "timestamp_gap"),
                                               (3, .12, "non_increasing_timestamp")]:
            pipe = self.pipeline()
            for frame in range(3):
                pipe.process_record(record(frame), timestamp=frame * .06)
            result = pipe.process_record(record(next_frame), timestamp=timestamp)[0]
            self.assertEqual(result["reset_reason"], expected)
            self.assertEqual(result["label"], "other")

    def test_release_and_explicit_identity_reset(self):
        pipe = self.pipeline()
        for frame in range(3):
            pipe.process_record(record(frame), timestamp=frame * .06)
        self.assertEqual(pipe.process_record(record(3, p=pose(False)), timestamp=.18)[0]["label"], "other")
        pipe.reset("0")
        self.assertEqual(pipe.process_record(record(4), timestamp=.24)[0]["label"], "other")

    def test_health_and_frame_error_are_fail_closed(self):
        for field in ("tracked", "suspect", "lifecycle"):
            r = record()
            del r["diagnostics"]["hands"]["0"][field]
            self.assertEqual(self.pipeline().process_record(r, timestamp=0)[0]["label"], "invalid")
        r = record(); r["error"] = "tracking failed"
        self.assertEqual(self.pipeline().process_record(r, timestamp=0)[0]["label"], "invalid")

    def test_configuration_and_time_validation(self):
        for up in ([0, 0, 0], [np.nan, 1, 0], [0, 1]):
            with self.assertRaises(ValueError):
                GesturePipeline(up, coordinate_frame="test")
        for config in ({"hold_seconds": -1}, {"max_gap_seconds": 0}, {"min_direction_cosine": 0},
                       {"min_finger_curl": 2}, {"min_thumb_angle_deg": 181}, {"hold_seconds": True}):
            with self.assertRaises(ValueError):
                ThumbConfig(**config)
        for t in (float("nan"), True, "0"):
            with self.assertRaises(ValueError):
                self.pipeline().process_record(record(), timestamp=t)
        self.assertEqual(self.pipeline(hold_seconds=0).process_record(record(), timestamp=0)[0]["label"], "thumbs_up")


class CliTests(unittest.TestCase):
    def test_explicit_timestamps_configuration_and_line_errors(self):
        script = Path(__file__).resolve().parents[1] / "tools/classify_thumb_gestures.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, out, csvpath, config = (root / name for name in ("input.jsonl", "output.jsonl", "features.csv", "config.json"))
            r = record(); r["time_s"] = 123.45
            source.write_text(json.dumps(r) + "\n", encoding="utf-8")
            config.write_text('{"hold_seconds": 0}', encoding="utf-8")
            command = [sys.executable, str(script), "--input", str(source), "--output-jsonl", str(out),
                       "--output-csv", str(csvpath), "--timestamp-key", "time_s", "--up", "0", "1", "0",
                       "--coordinate-frame", "synthetic_y_up", "--config", str(config)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            first = json.loads(out.read_text().splitlines()[0])
            self.assertEqual(first["timestamp_seconds"], 123.45)
            self.assertEqual(first["timestamp_source"], "field:time_s")
            self.assertEqual(first["label"], "thumbs_up")
            source.write_text(json.dumps(r) + "\nnot json\n", encoding="utf-8")
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Input line 2", failed.stderr)

    def test_cli_outputs_and_refuses_input_overwrite(self):
        script = Path(__file__).resolve().parents[1] / "tools/classify_thumb_gestures.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, out, csvpath = (root / name for name in ("input.jsonl", "output.jsonl", "features.csv"))
            original = "".join(json.dumps(record(i)) + "\n" for i in range(6))
            source.write_text(original, encoding="utf-8")
            command = [sys.executable, str(script), "--input", str(source), "--output-jsonl", str(out),
                       "--output-csv", str(csvpath), "--fps", "30", "--up", "0", "1", "0",
                       "--coordinate-frame", "synthetic_y_up"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(rows), 12)
            self.assertEqual(rows[-2]["label"], "thumbs_up")
            self.assertEqual(rows[-1]["label"], "invalid")
            with csvpath.open(newline="") as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(len(table), 12)
            self.assertEqual(table[-1]["index_curl"], "")
            self.assertEqual(table[-2]["timestamp_source"], "frame_index_over_fps")
            command[command.index("--output-jsonl") + 1] = str(source)
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(source.read_text(), original)


if __name__ == "__main__":
    unittest.main()
