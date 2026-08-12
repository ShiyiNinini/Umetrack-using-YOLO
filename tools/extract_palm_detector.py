#!/usr/bin/env python3
"""Extract MediaPipe's standalone palm TFLite model from a .task bundle."""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.realtime.palm import extract_palm_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path, help="Path to hand_landmarker.task")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path; defaults beside the .task as hand_detector.tflite",
    )
    args = parser.parse_args()
    output = args.output or args.task.with_name("hand_detector.tflite")
    extracted = extract_palm_model(args.task, output)
    print(extracted)


if __name__ == "__main__":
    main()
