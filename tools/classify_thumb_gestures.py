"""Stream existing UmeTrack diagnostic JSONL to features and gesture predictions."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.gestures import GesturePipeline, ThumbConfig
from lib.landmark_features.vector import MODES


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    clock = parser.add_mutually_exclusive_group(required=True)
    clock.add_argument("--fps", type=float, help="Explicit assumed recording FPS; not measured device time")
    clock.add_argument("--timestamp-key", help="Top-level input field containing a timestamp in seconds")
    parser.add_argument("--up", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--coordinate-frame", required=True, help="Frame of the input landmarks and up vector")
    parser.add_argument("--config", type=Path, help="JSON object overriding ThumbConfig thresholds")
    parser.add_argument("--input-mode", choices=MODES, default="geometry12")
    parser.add_argument("--slot-handedness", choices=("unknown", "umetrack"), default="unknown",
                        help="umetrack explicitly maps slot 0=left, 1=right; verify tracker identity first")
    return parser


SCALAR_NAMES = ["palm_scale_mm"] + [
    name + suffix for name in ("index", "middle", "ring", "pinky")
    for suffix in ("_pip_angle_deg", "_dip_angle_deg", "_curl", "_extension_ratio")
] + ["thumb_angle_deg", "thumb_extension_ratio", "thumb_tip_palm_distance", "thumb_index_tip_distance"]
CSV_FIELDS = ["frame_index", "timestamp_seconds", "timestamp_source", "hand_id",
              "handedness", "handedness_source",
              "coordinate_frame", "coordinate_units", "feature_version", "valid",
              "lifecycle", "suspect", "pose_health_reason", "raw_label", "label", "reason",
              "reset_reason", "stabilizing", "direction_cosine"] + SCALAR_NAMES


def run(args):
    paths = [args.input.resolve(), args.output_jsonl.resolve(), args.output_csv.resolve()]
    if len(set(paths)) != 3:
        raise ValueError("Input, output JSONL and output CSV must be different files")
    if args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0):
        raise ValueError("fps must be finite and positive")
    config = ThumbConfig()
    if args.config:
        overrides = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(overrides, dict):
            raise ValueError("Config must be a JSON object")
        config = ThumbConfig(**overrides)
    pipeline = GesturePipeline(args.up, coordinate_frame=args.coordinate_frame, config=config,
                               input_mode=args.input_mode,
                               slot_handedness={"0": "left", "1": "right"}
                               if args.slot_handedness == "umetrack" else None)
    count, valid, gestures = 0, 0, 0
    with args.input.open(encoding="utf-8-sig") as source:
        for path in paths[1:]:
            path.parent.mkdir(parents=True, exist_ok=True)
        with args.output_jsonl.open("w", encoding="utf-8") as js, args.output_csv.open("w", newline="", encoding="utf-8") as cs:
            writer = csv.DictWriter(cs, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("Expected a JSON object")
                    if args.fps is not None:
                        frame = record.get("frame_index")
                        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
                            raise ValueError("frame_index must be a nonnegative integer")
                        timestamp = frame / args.fps
                        timestamp_source = "frame_index_over_fps"
                    else:
                        timestamp = record[args.timestamp_key]
                        timestamp_source = "field:" + args.timestamp_key
                    rows = pipeline.process_record(record, timestamp=timestamp, timestamp_source=timestamp_source)
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"Input line {line_number}: {exc}") from exc
                for row in rows:
                    js.write(json.dumps(row, allow_nan=False) + "\n")
                    flattened = {key: row.get(key) for key in CSV_FIELDS}
                    if row["features"]:
                        flattened.update(row["features"]["scalars"])
                        flattened["feature_version"] = row["features"]["feature_version"]
                    writer.writerow(flattened)
                    count += 1
                    valid += int(row["valid"])
                    gestures += int(row["label"] in ("thumbs_up", "thumbs_down"))
    return {"hand_samples": count, "valid_samples": valid, "invalid_samples": count - valid,
            "stabilized_thumb_samples": gestures}


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), sort_keys=True))
    except (ValueError, TypeError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
