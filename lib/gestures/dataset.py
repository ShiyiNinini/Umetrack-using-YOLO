"""Join human annotations to per-hand feature records; never generate labels."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from lib.landmark_features.geometry import FEATURE_VERSION, unit
from lib.landmark_features.vector import VECTOR_VERSION, feature_names, model_input

SPLITS = ("train", "validation", "test")
COLUMNS = ("recording_id", "features_path", "participant_id", "session_id", "hand_id",
           "start_frame", "end_frame", "label", "split")


def read_annotations(manifest, group_by="participant_id"):
    manifest = Path(manifest).resolve()
    if group_by not in ("participant_id", "session_id"):
        raise ValueError("group_by must be participant_id or session_id")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or set(reader.fieldnames) != set(COLUMNS):
            raise ValueError("Annotation columns must be: " + ",".join(COLUMNS))
        rows = []
        for line, item in enumerate(reader, 2):
            if None in item or any(item.get(key) is None for key in COLUMNS):
                raise ValueError(f"Malformed CSV row {line}")
            row = {key: item[key].strip() for key in COLUMNS}
            if not all(row.values()):
                raise ValueError(f"Every annotation field is required, row {line}")
            if row["hand_id"] not in ("0", "1") or row["split"] not in SPLITS:
                raise ValueError(f"Invalid hand_id or split, row {line}")
            if row["label"] == "invalid":
                raise ValueError("invalid tracking is not a gesture training label")
            for key in ("start_frame", "end_frame"):
                row[key] = int(row[key])
            if not 0 <= row["start_frame"] <= row["end_frame"]:
                raise ValueError(f"Invalid inclusive frame interval, row {line}")
            row["features_path"] = (manifest.parent / row["features_path"]).resolve()
            rows.append(row)
    if not rows:
        raise ValueError("Manifest has no human annotations yet")
    owners, recordings, paths, intervals = {}, {}, {}, defaultdict(list)
    for row in rows:
        group = row["participant_id"] if group_by == "participant_id" else (row["participant_id"], row["session_id"])
        if group in owners and owners[group] != row["split"]:
            raise ValueError(f"Group leakage: {group} occurs in different splits")
        owners[group] = row["split"]
        recording = row["recording_id"]
        identity = (row["features_path"], row["participant_id"], row["session_id"], row["split"])
        if recording in recordings and recordings[recording] != identity:
            raise ValueError(f"Inconsistent recording metadata: {recording}")
        recordings[recording] = identity
        path = row["features_path"]
        if path in paths and paths[path] != recording:
            raise ValueError("A feature file cannot be renamed into multiple recording IDs")
        paths[path] = recording
        intervals[(recording, row["hand_id"])].append(row)
    for key, spans in intervals.items():
        ordered = sorted(spans, key=lambda r: r["start_frame"])
        if any(a["end_frame"] >= b["start_frame"] for a, b in zip(ordered, ordered[1:])):
            raise ValueError(f"Overlapping annotation intervals for {key}")
    return rows


def prepare_dataset(manifest, output_dir, *, mode="geometry12", group_by="participant_id"):
    names = feature_names(mode)
    annotations = read_annotations(manifest, group_by)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError("Use a new output directory to preserve existing datasets")
    by_path = defaultdict(list)
    for index, annotation in enumerate(annotations):
        by_path[annotation["features_path"]].append((index, annotation))
    samples, vectors, accepted = [], [], Counter()
    invalid_count, context = 0, None
    for path, spans in by_path.items():
        seen = set()
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Feature row must be an object")
                    frame, hand = row.get("frame_index"), row.get("hand_id")
                    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0 or hand not in ("0", "1"):
                        raise ValueError("Invalid frame_index or hand_id")
                    key = (frame, hand)
                    if key in seen:
                        raise ValueError("Duplicate frame/hand sample")
                    seen.add(key)
                    matches = [(i, a) for i, a in spans if a["hand_id"] == hand
                               and a["start_frame"] <= frame <= a["end_frame"]]
                    if not matches:
                        continue
                    index, annotation = matches[0]
                    if row.get("valid") is not True:
                        invalid_count += 1
                        continue
                    if row.get("tracked") is not True or row.get("lifecycle") != "tracking" or row.get("suspect") is not False:
                        raise ValueError("Row claims valid but tracking health disagrees")
                    frame_name = row.get("coordinate_frame")
                    if not isinstance(frame_name, str) or not frame_name.strip() or row.get("coordinate_units") != "mm":
                        raise ValueError("Coordinate frame and millimetre units are required")
                    up = unit(row.get("up_world"))
                    if context is None:
                        context = {"coordinate_frame": frame_name, "coordinate_units": "mm", "up_world": up.tolist()}
                    elif frame_name != context["coordinate_frame"] or not np.allclose(up, context["up_world"], atol=1e-8, rtol=0):
                        raise ValueError("Mixed coordinate frames/up conventions; transform before preparing data")
                    vector = model_input(row["features"], up, mode)
                    handedness = row.get("handedness") or "unknown"
                    if handedness not in ("left", "right", "unknown"):
                        raise ValueError("Invalid handedness metadata")
                    vectors.append(vector["values"])
                    samples.append({
                        "recording_id": annotation["recording_id"], "participant_id": annotation["participant_id"],
                        "session_id": annotation["session_id"], "hand_id": hand, "handedness": handedness,
                        "frame_index": frame, "label": annotation["label"], "split": annotation["split"],
                    })
                    accepted[index] += 1
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"{path}, line {line_number}: {exc}") from exc
    empty = [index + 2 for index in range(len(annotations)) if not accepted[index]]
    if empty:
        raise ValueError(f"Annotation CSV rows have no valid matching samples: {empty}")
    classes = sorted({s["label"] for s in samples})
    if len(classes) < 2 or "other" not in classes:
        raise ValueError("Provide at least two classes, including human-labelled other examples")
    for split in SPLITS:
        if {s["label"] for s in samples if s["split"] == split} != set(classes):
            raise ValueError(f"Every class must have valid examples in {split}")
    metadata = {
        "dataset_version": "umetrack_gesture_dataset_v1", "feature_version": FEATURE_VERSION,
        "vector_version": VECTOR_VERSION, "input_mode": mode, "feature_names": list(names),
        "input_size": len(names), "classes": classes, "group_by": group_by,
        "context": context, "label_source": "human_annotation_manifest",
        "manifest_path": str(Path(manifest).resolve()), "skipped_invalid_samples": invalid_count,
        "sample_counts": {split: dict(Counter(s["label"] for s in samples if s["split"] == split)) for split in SPLITS},
        "hand_counts": dict(Counter(s["handedness"] for s in samples)),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    arrays = {name: np.asarray([s[name] for s in samples]) for name in samples[0]}
    np.savez_compressed(output_dir / "dataset.npz", X=np.asarray(vectors, dtype=np.float32), **arrays)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Copy exact annotations for provenance, not automatically inferred labels.
    (output_dir / "annotations.csv").write_bytes(Path(manifest).read_bytes())
    return metadata
