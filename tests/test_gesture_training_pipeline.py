"""Prepared regression tests; no training is performed by these tests."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lib.gestures import GesturePipeline, ThumbConfig
from lib.gestures.dataset import COLUMNS, prepare_dataset, read_annotations
from lib.gestures.training import load_dataset
from lib.landmark_features import extract_features
from lib.landmark_features.vector import GEOMETRY_NAMES, model_input
from test_thumb_gestures import pose, record


class VectorAndTwoHandTests(unittest.TestCase):
    def test_modes_have_fixed_names_and_dimensions(self):
        features = extract_features(pose())
        for mode, length in (("geometry12", 12), ("coordinates64", 64), ("combined75", 75)):
            vector = model_input(features, [0, 1, 0], mode)
            self.assertEqual(len(vector["values"]), length)
            self.assertEqual(len(vector["names"]), length)
            self.assertEqual(vector["values"][-1], 1)
        self.assertEqual(model_input(features, [0, 1, 0])["names"], list(GEOMETRY_NAMES))

    def test_direction_survives_local_normalization(self):
        up = extract_features(pose())
        down = extract_features(pose() @ np.diag([-1, -1, 1]))
        a, b = (model_input(f, [0, 1, 0], "coordinates64")["values"] for f in (up, down))
        np.testing.assert_allclose(a[:-1], b[:-1], atol=1e-12)
        self.assertEqual(a[-1], 1)
        self.assertEqual(b[-1], -1)

    def test_both_hands_can_have_different_labels_and_vectors(self):
        pipe = GesturePipeline([0, 1, 0], coordinate_frame="test", config=ThumbConfig(hold_seconds=0),
                               slot_handedness={"0": "left", "1": "right"})
        data = record()
        data["diagnostics"]["hands"]["1"] = record(p=pose() @ np.diag([-1, -1, 1]))["diagnostics"]["hands"]["0"]
        rows = pipe.process_record(data, timestamp=0)
        self.assertEqual([r["handedness"] for r in rows], ["left", "right"])
        self.assertEqual([r["label"] for r in rows], ["thumbs_up", "thumbs_down"])
        self.assertEqual([r["model_input"]["values"][-1] for r in rows], [1, -1])
        data["frame_index"] = 1
        del data["diagnostics"]["hands"]["0"]
        rows = pipe.process_record(data, timestamp=.03)
        self.assertIsNone(rows[0]["model_input"])
        self.assertEqual(rows[1]["label"], "thumbs_down")

    def test_unknown_handedness_is_not_guessed(self):
        pipe = GesturePipeline([0, 1, 0], coordinate_frame="test")
        self.assertIsNone(pipe.process_record(record(), timestamp=0)[0]["handedness"])
        with self.assertRaises(ValueError):
            GesturePipeline([0, 1, 0], coordinate_frame="test", slot_handedness={"0": "left", "1": "left"})


class DatasetTests(unittest.TestCase):
    def write_manifest(self, root, rows):
        target = root / "annotations.csv"
        with target.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return target

    def annotation(self, split="train", hand="0", label="thumbs_up", frame=0):
        return dict(recording_id=split, features_path=split + ".jsonl", participant_id=split,
                    session_id="s1", hand_id=hand, start_frame=frame, end_frame=frame, label=label, split=split)

    def fixture(self, root):
        annotations = []
        for split in ("train", "validation", "test"):
            pipe = GesturePipeline([0, 1, 0], coordinate_frame="test", config=ThumbConfig(hold_seconds=0))
            rows = []
            for frame, label in enumerate(("thumbs_up", "thumbs_down", "other")):
                data = record(frame)
                data["diagnostics"]["hands"]["1"] = data["diagnostics"]["hands"]["0"].copy()
                rows.extend(pipe.process_record(data, timestamp=frame * .03))
                for hand in ("0", "1"):
                    annotations.append(self.annotation(split, hand, label, frame))
            (root / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return self.write_manifest(root, annotations)

    def test_labels_are_annotations_not_rules_and_hands_are_separate_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            prepare_dataset(manifest, root / "built")
            data, meta = load_dataset(root / "built")
            self.assertEqual(data["X"].shape, (18, 12))
            self.assertEqual(set(data["hand_id"]), {"0", "1"})
            self.assertEqual(set(data["label"]), {"thumbs_up", "thumbs_down", "other"})
            self.assertEqual(meta["label_source"], "human_annotation_manifest")

    def test_group_leakage_and_overlapping_annotations_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = self.annotation(), self.annotation("validation")
            b["participant_id"] = a["participant_id"]
            with self.assertRaisesRegex(ValueError, "Group leakage"):
                read_annotations(self.write_manifest(root, [a, b]))
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                read_annotations(self.write_manifest(root, [a, a]))

    def test_coordinate_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            path = root / "validation.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["up_world"] = [0, -1, 0]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "Mixed coordinate"):
                prepare_dataset(manifest, root / "built")

    def test_empty_template_cannot_create_a_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "no human annotations"):
                prepare_dataset(self.write_manifest(root, []), root / "built")


if __name__ == "__main__":
    unittest.main()
