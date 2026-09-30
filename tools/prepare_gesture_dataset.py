"""Build a labelled per-hand dataset only when explicitly invoked."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.gestures.dataset import prepare_dataset
from lib.landmark_features.vector import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-mode", choices=MODES, default="geometry12")
    parser.add_argument("--group-by", choices=("participant_id", "session_id"), default="participant_id")
    args = parser.parse_args()
    try:
        result = prepare_dataset(args.annotations, args.output_dir, mode=args.input_mode, group_by=args.group_by)
        print(json.dumps({"samples": result["sample_counts"], "input_size": result["input_size"]}, indent=2))
    except (ValueError, TypeError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
