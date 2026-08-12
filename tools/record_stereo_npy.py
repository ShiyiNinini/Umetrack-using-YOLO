#!/usr/bin/env python3
"""Record raw T265 stereo frames plus calibration for offline replay."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from lib.realtime.calibration import calibration_to_jsonable
from lib.realtime.capture import RealSenseStereoCapture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--frames", type=int, default=600)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    capture = RealSenseStereoCapture()
    lefts, rights, times = [], [], []
    try:
        for frame in capture.frames():
            lefts.append(frame.left.copy())
            rights.append(frame.right.copy())
            times.append(frame.left_time)
            if len(lefts) % 100 == 0:
                print(f"{len(lefts)}/{args.frames} frames", file=sys.stderr)
            if len(lefts) >= args.frames:
                break
        calibration = capture.calibration
    finally:
        capture.close()

    np.save(os.path.join(args.output_dir, "left.npy"), np.stack(lefts))
    np.save(os.path.join(args.output_dir, "right.npy"), np.stack(rights))
    np.save(os.path.join(args.output_dir, "timestamps.npy"), np.asarray(times))
    with open(os.path.join(args.output_dir, "calibration.json"), "w") as fp:
        json.dump(calibration_to_jsonable(calibration), fp, indent=2)
    print(f"Recorded {len(lefts)} frames to {args.output_dir}")


if __name__ == "__main__":
    main()
