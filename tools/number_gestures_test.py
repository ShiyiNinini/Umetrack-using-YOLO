"""
T265 test tool for the number_1/2/3 gesture recognizer.

1) LIVE (T265 connected):
    python tools/number_gestures_test.py --session s1 --calibration CAL.json --model-choice pipeline2
    Keys (click the preview window first):
    1 / 2 / 3 / 0 = true label (0 = none)
    p / b         = palm / back of hand faces the camera
    SPACE         = start / stop labelling
    r             = reset tracking
    q             = quit

   Press the key first, then change pose. On quit, saves tmp/s1.jsonl,
   tmp/s1_labels.csv and tmp/s1.csv and prints the accuracy report.

2) OFFLINE (re-score a saved recording, no camera):
    python tools/number_gestures_test.py --input tmp/s1.jsonl --labels tmp/s1_labels.csv --output-csv tmp/s1_v2.csv

3) DEMO (synthetic check of the tool, not an accuracy result):
    python tools/number_gestures_test.py --demo
"""

from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from lib.gestures.recognizers.finger_geometry import (  # noqa: E402
    all_finger_features, thumb_features)
from lib.gestures.recognizers.number import FINGERS, classify_number  # noqa: E402
from lib.gestures.registry import build_gesture_engine  # noqa: E402
from lib.gestures.tracking_adapter import TrackingAdapter  # noqa: E402

CSV_FIELDS = (["time_s", "frame_index", "hand", "view", "truth", "engine_state",
               "rule_gesture", "reason"]
              + [f + s for f in FINGERS for s in ("_curl", "_ratio")]
              + ["thumb_angle_deg", "thumb_palm_distance"])


def load_labels(path):
    """Labels CSV -> list of (start_s, end_s, truth, view)."""
    if path is None:
        return []
    ranges = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.DictReader(f), 2):
            try:
                start, end = float(row["start_s"]), float(row["end_s"])
                truth, view = row["truth"].strip(), (row.get("view") or "unknown").strip()
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"labels line {n}: need start_s,end_s,truth[,view]") from exc
            if end <= start:
                raise ValueError(f"labels line {n}: end_s must be after start_s")
            if truth not in ("number_1", "number_2", "number_3", "none"):
                raise ValueError(f"labels line {n}: truth must be number_1/2/3 or none")
            ranges.append((start, end, truth, view))
    return ranges


def label_at(t, ranges):
    """(truth, view, seconds since this range started) or None."""
    for start, end, truth, view in ranges:
        if start <= t < end:
            return truth, view, t - start
    return None


def read_records(path):
    """Yield JSON frame records; skip log lines the realtime script may print."""
    skipped = 0
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                skipped += 1 if line else 0
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if isinstance(record, dict) and "frame_index" in record and "diagnostics" in record:
                yield record
            else:
                skipped += 1
    read_records.skipped = skipped


def record_time(record, fps):
    gestures = record.get("gestures")
    if isinstance(gestures, dict) and "timestamp_s" in gestures:
        return float(gestures["timestamp_s"])
    if fps is None:
        raise ValueError("record has no gestures.timestamp_s; record with --gestures "
                         "or pass --fps")
    return record["frame_index"] / fps


NUMBERS = ("number_1", "number_2", "number_3")


def evaluate(input_path, output_csv, labels_path=None, fps=None, settle_s=1.0):
    ranges = load_labels(labels_path)
    adapter, engine = TrackingAdapter(), build_gesture_engine()
    stats = Counter()
    report = defaultdict(Counter)   # (view, truth) -> counts
    confusion = defaultdict(Counter)  # (view, truth) -> engine output counts (settled)
    reasons = defaultdict(Counter)    # (view, truth) -> rule miss reasons (settled)
    t0 = None
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in read_records(input_path):
            t = record_time(record, fps)
            t0 = t if t0 is None else t0
            rel = t - t0
            # The adapter reads .frame_index and .diagnostics, as in the realtime loop.
            frame = adapter.from_result(
                SimpleNamespace(frame_index=int(record["frame_index"]),
                                diagnostics=record["diagnostics"]), timestamp_s=t)
            result = engine.update(frame)
            active = {s.hand_id: s.gesture for s in result.states}
            stats["frames"] += 1

            label = label_at(rel, ranges) if ranges else ("unlabelled", "unknown", rel)
            if label is None:
                continue
            truth, view, into_range = label
            valid = [h for h in frame.hands if h.valid]
            stats[f"labelled_frames:{truth}"] += 1
            stats[f"tracked_frames:{truth}"] += int(bool(valid))
            for hand in valid:
                points = hand.landmarks_world_mm
                decision = classify_number(points)
                fingers, thumb = all_finger_features(points), thumb_features(points)
                row = {"time_s": round(rel, 3), "frame_index": record["frame_index"],
                       "hand": hand.handedness, "view": view, "truth": truth,
                       "engine_state": active.get(hand.hand_id, "none"),
                       "rule_gesture": decision["gesture"] or "none",
                       "reason": decision["reason"],
                       "thumb_angle_deg": round(thumb["thumb_angle_deg"], 2),
                       "thumb_palm_distance": round(thumb["thumb_palm_distance"], 4)}
                for f in FINGERS:
                    row[f + "_curl"] = round(fingers[f]["curl"], 4)
                    row[f + "_ratio"] = round(fingers[f]["extension_ratio"], 4)
                writer.writerow(row)
                stats["rows"] += 1
                key, engine_out = (view, truth), row["engine_state"]
                settled = into_range >= settle_s
                report[key]["frames"] += 1
                report[key]["correct"] += engine_out == truth
                report[key]["wrong_number"] += engine_out in NUMBERS and engine_out != truth
                if settled:
                    report[key]["settled"] += 1
                    report[key]["settled_correct"] += engine_out == truth
                    confusion[key][engine_out] += 1
                    if row["rule_gesture"] != truth:
                        reasons[key][row["reason"]] += 1
    stats["skipped_lines"] = getattr(read_records, "skipped", 0)
    stats.report, stats.confusion, stats.reasons = report, confusion, reasons
    return stats


def pct(part, whole):
    return f"{100 * part / whole:5.1f}%" if whole else "   n/a"


def print_report(stats, settle_s):
    print(f"Frames read: {stats['frames']}   CSV rows written: {stats['rows']}"
          f"   non-JSON lines skipped: {stats['skipped_lines']}")
    print("\n=== Hand tracking (UmeTrack) per label ===")
    for key in sorted(k for k in stats if k.startswith("labelled_frames:")):
        truth = key.split(":", 1)[1]
        total, tracked = stats[key], stats[f"tracked_frames:{truth}"]
        print(f"  {truth:10s} {total:6d} frames, hand tracked in {pct(tracked, total)}")
    print("  (untracked frames have no row and are not counted below)")

    print(f"\n=== Accuracy (settled = after {settle_s:.1f} s into each label) ===")
    print(f"{'view':11s}{'label':11s}{'frames':>7s}{'accuracy':>10s}{'settled':>10s}{'wrong num':>11s}")
    for (view, truth), c in sorted(stats.report.items()):
        print(f"{view:11s}{truth:11s}{c['frames']:7d}{pct(c['correct'], c['frames']):>10s}"
              f"{pct(c['settled_correct'], c['settled']):>10s}"
              f"{pct(c['wrong_number'], c['frames']):>11s}")

    outputs = ["none", *NUMBERS]
    print("\n=== Confusion (settled frames; rows = true, columns = engine) ===")
    print(f"{'view':11s}{'label':11s}" + "".join(f"{o:>10s}" for o in outputs))
    for (view, truth), c in sorted(stats.confusion.items()):
        print(f"{view:11s}{truth:11s}" + "".join(f"{c[o]:10d}" for o in outputs))

    print("\n=== Most common reasons the rules missed (settled frames) ===")
    for (view, truth), c in sorted(stats.reasons.items()):
        top = "; ".join(f"{r} ({n})" for r, n in c.most_common(3))
        print(f"  {view} {truth}: {top}")


# ---------------------------------------------------------------------------
# --demo: synthetic recording for checking the tool without a camera
# ---------------------------------------------------------------------------
# UmeTrack order: finger chains (MCP, PIP, DIP, TIP) and thumb (6, 7, 0).
DEMO_CHAINS = {"index": (8, 9, 10, 1), "middle": (11, 12, 13, 2),
          "ring": (14, 15, 16, 3), "pinky": (17, 18, 19, 4)}
DEMO_BONES = (25.0, 20.0, 20.0)
DEMO_BEND = {"extended": 0.0, "curled": 70.0}   # degrees bent at PIP and at DIP
DEMO_POSES = {"number_1": ("extended", "curled", "curled", "curled"),
         "number_2": ("extended", "extended", "curled", "curled"),
         "number_3": ("extended", "extended", "extended", "curled"),
         "none": ("curled", "curled", "curled", "curled")}   # a fist
# (start_s, end_s, truth); a tracking loss is inserted at 20-21 s
DEMO_SCRIPT = [(0, 8, "number_1"), (8, 16, "number_2"), (16, 26, "number_3"), (26, 34, "none")]


def _demo_hand(pose, rng, noise_mm):
    p = np.zeros((21, 3))
    for x, (finger, chain), shape in zip((30, 10, -10, -30), DEMO_CHAINS.items(), DEMO_POSES[pose]):
        p[chain[0]] = (x, 60, 0)
        direction, bend = np.array([0.0, 1.0, 0.0]), np.radians(DEMO_BEND[shape])
        for i, (joint, length) in enumerate(zip(chain[1:], DEMO_BONES)):
            if i > 0:   # rotate towards -z by the bend angle at PIP and DIP
                c, s = np.cos(bend), np.sin(bend)
                direction = np.array([0, direction[1] * c + direction[2] * s,
                                      -direction[1] * s + direction[2] * c])
            p[joint] = p[chain[i]] + direction * length
    p[6], p[7], p[0] = (35, 15, 0), (35, 30, 0), (35, 45, 0)   # thumb tucked
    p[20] = (0, 40, 0)
    p += rng.normal(0, noise_mm, p.shape)
    return p + (0, -50, 450)   # roughly in front of a head-mounted camera


def _demo_entry(points):
    if points is None:
        return {"tracked": False, "landmarks": None, "lifecycle": "absent", "suspect": False}
    return {"tracked": True, "landmarks": points.round(3).tolist(),
            "lifecycle": "tracking", "suspect": False}

def make_demo(jsonl_path, labels_path, fps=30.0, noise_mm=1.5, seed=0):
    """Write a SYNTHETIC recording (same format as --gestures --json-output) and
    its labels file, with a 1 s tracking loss at 20-21 s. Proves the tool works
    end to end without a camera; NOT an accuracy result."""
    rng = np.random.default_rng(seed)
    jsonl_path, labels_path = Path(jsonl_path), Path(labels_path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    start_clock = 1000.0   # capture clock is not zero-based
    frames = int(DEMO_SCRIPT[-1][1] * fps)
    with jsonl_path.open("w", encoding="utf-8") as out:
        out.write("Loading model... (a log line like the realtime script prints)\n")
        for i in range(frames):
            t = i / fps
            pose = next(truth for s, e, truth in DEMO_SCRIPT if s <= t < e)
            points = None if 20.0 <= t < 21.0 else _demo_hand(pose, rng, noise_mm)
            record = {"frame_index": i, "detection_ran": i % 10 == 0,
                      "diagnostics": {"hands": {"0": _demo_entry(None),
                                                "1": _demo_entry(points)}},
                      "gestures": {"schema_version": "gesture_result_v1", "frame_id": i,
                                   "timestamp_s": start_clock + t, "states": [], "events": []}}
            out.write(json.dumps(record) + "\n")
    with labels_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s", "truth", "view"])
        for s, e, truth in DEMO_SCRIPT:   # leave 0.5 s out after each change
            writer.writerow([s + 0.5, e, truth, "synthetic"])
    return frames



# ---------------------------------------------------------------------------
# Live T265 mode
# ---------------------------------------------------------------------------
TRUTH_KEYS = {ord("1"): "number_1", ord("2"): "number_2",
              ord("3"): "number_3", ord("0"): "none"}
VIEW_KEYS = {ord("p"): "palm", ord("b"): "back"}


class Labeller:
    """Turns key presses into label ranges: (start_s, end_s, truth, view),
    in seconds from the first frame, matching the offline labels CSV."""

    def __init__(self):
        self.truth, self.view, self.recording = "none", "palm", False
        self.ranges, self._open = [], None

    def _close(self, t):
        if self._open is not None:
            start, truth, view = self._open
            if t > start:
                self.ranges.append((round(start, 3), round(t, 3), truth, view))
            self._open = None

    def key(self, key, t):
        if key == ord(" "):
            self.recording = not self.recording
            self._close(t)
        elif key in TRUTH_KEYS:
            self._close(t)
            self.truth = TRUTH_KEYS[key]
        elif key in VIEW_KEYS:
            self._close(t)
            self.view = VIEW_KEYS[key]
        else:
            return
        if self.recording:
            self._open = (t, self.truth, self.view)

    def finish(self, t):
        self._close(t)
        return self.ranges

    def save(self, path):
        with Path(path).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["start_s", "end_s", "truth", "view"])
            writer.writerows(self.ranges)


def overlay_lines(frame, result):
    """Text for the preview: per tracked hand, engine label + rule explanation."""
    active = {s.hand_id: s.gesture for s in result.states}
    lines = []
    for hand in frame.hands:
        if not hand.valid:
            lines.append(f"{hand.handedness}: not tracked")
            continue
        decision = classify_number(hand.landmarks_world_mm)
        states = " ".join(f"{f[:3]}={decision['finger_states'][f][:3]}" for f in FINGERS)
        thumb = "out" if decision["thumb_out"] else "in"
        lines.append(f"{hand.handedness}: {active.get(hand.hand_id, 'none').upper()}")
        lines.append(f"  {states} thumb={thumb}  why: {decision['reason']}")
    return lines


def run_live_loop(stereo_frames, process_fn, preview_fn, show_fn, jsonl_path, labeller,
                  max_frames=None):
    """Core live loop, kept free of camera/torch imports so it can be tested with fakes.

    stereo_frames : iterable of frames with .left_time/.right_time
    process_fn    : (index, frame) -> tracking result (.frame_index, .diagnostics, .to_jsonable())
    preview_fn    : (frame, result, fps) -> image
    show_fn       : (image, text_lines) -> key code (or -1)
    """
    adapter, engine = TrackingAdapter(), build_gesture_engine()
    t0, started, count, t = None, time.perf_counter(), 0, 0.0
    with Path(jsonl_path).open("w", encoding="utf-8") as out:
        for index, stereo in enumerate(stereo_frames):
            if max_frames is not None and index >= max_frames:
                break
            capture_t = (stereo.left_time + stereo.right_time) / 2.0
            t0 = capture_t if t0 is None else t0
            t = capture_t - t0
            result = process_fn(index, stereo)
            frame = adapter.from_result(result, timestamp_s=capture_t)
            gestures = engine.update(frame)
            record = result.to_jsonable()
            record["gestures"] = gestures.to_jsonable()
            out.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            count += 1

            status = (f"truth={labeller.truth} view={labeller.view}  "
                      + ("LABELLING (space=stop)" if labeller.recording else "space=start labelling"))
            image = preview_fn(stereo, result, count / max(time.perf_counter() - started, 1e-9))
            key = show_fn(image, [status] + overlay_lines(frame, gestures))
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                adapter.reset()
                engine.reset()
                reset_fn = getattr(process_fn, "reset", None)
                if reset_fn:
                    reset_fn()
            else:
                labeller.key(key, t)
    labeller.finish(t)
    return count


def run_live(rt_argv, session, settle_s):
    """Set up the real T265 pipeline exactly like the team's realtime script."""
    import cv2
    import run_yolo_obb_umetrack_realtime as rt

    args = rt.build_parser().parse_args(rt_argv)
    args.yolo_model = rt.resolve_model_path(args.yolo_model, args.model_choice)
    for path in (args.calibration, args.yolo_model):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    calibration = rt.load_stereo_calibration(args.calibration)
    capture = rt.RealSenseStereoCapture(stream="infrared", width=848, height=800,
                                        fps=args.realsense_fps, exposure_us=args.exposure_us,
                                        gain=args.gain)
    try:
        rt._validate_calibration(calibration, capture.calibration)
        runtime = rt._make_runtime(args, calibration)

        def process_fn(index, frame):
            if frame.left.shape != (800, 848) or frame.right.shape != (800, 848):
                raise ValueError("RealSense native fisheye frames must be exactly 848x800")
            return rt.process_frame(runtime, index, frame)

        def reset_tracking():   # same reset as the team script's "r" key
            runtime.previous_poses.clear()
            runtime.displayable_hands.clear()
            for name in ("projection_observations", "previous_landmarks", "suspect_hands",
                         "force_detect_hands", "pose_health_reasons", "early_seed_status"):
                value = getattr(runtime, name, None)
                if hasattr(value, "clear"):
                    value.clear()
            if hasattr(runtime.tracker, "reset_history"):
                runtime.tracker.reset_history([0, 1])
            for hand in (0, 1):
                if hasattr(runtime.coordinator, "mark_absent"):
                    runtime.coordinator.mark_absent(hand)
        process_fn.reset = reset_tracking

        def preview_fn(frame, result, fps):
            return rt._preview(frame, runtime, result, fps, show_yolo_boxes=args.show_yolo_boxes)

        def show_fn(image, lines):
            for k, line in enumerate(lines):
                y = 25 + 24 * k
                cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 255) if k else (0, 0, 255), 1)
            cv2.imshow("number gesture T265 test (q to quit)", image)
            return cv2.waitKey(1) & 0xFF

        paths = session_paths(session)
        labeller = Labeller()
        count = run_live_loop(capture.frames(), process_fn, preview_fn, show_fn,
                              paths["jsonl"], labeller, args.max_frames)
    finally:
        capture.close()
        cv2.destroyAllWindows()
    labeller.save(paths["labels"])
    print(f"Saved {count} frames to {paths['jsonl']} and {len(labeller.ranges)} "
          f"label ranges to {paths['labels']}\n")
    if labeller.ranges:
        stats = evaluate(paths["jsonl"], paths["csv"], paths["labels"], settle_s=settle_s)
        print_report(stats, settle_s)
        print(f"\nPer-frame details: {paths['csv']}")
    else:
        print("No labelled time (SPACE was never pressed), so nothing to score.")


def session_paths(session):
    base = REPO / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    return {"jsonl": base / f"{session}.jsonl", "labels": base / f"{session}_labels.csv",
            "csv": base / f"{session}.csv"}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Any other options (--calibration, --model-choice, --realsense-fps, ...) "
               "are passed to the team's realtime pipeline in live mode.")
    parser.add_argument("--session", help="LIVE: name for the files saved in tmp/")
    parser.add_argument("--input", type=Path, help="OFFLINE: JSONL recording to score")
    parser.add_argument("--labels", type=Path, help="OFFLINE: start_s,end_s,truth,view CSV")
    parser.add_argument("--output-csv", type=Path, help="OFFLINE: per-frame result CSV")
    parser.add_argument("--fps", type=float,
                        help="OFFLINE: only if records lack gestures.timestamp_s (assumed)")
    parser.add_argument("--demo", action="store_true", help="synthetic check, no camera")
    parser.add_argument("--settle", type=float, default=1.0,
                        help="seconds ignored at the start of each label range (default 1.0)")
    args, rest = parser.parse_known_args(argv)
    if args.fps is not None and not args.fps > 0:
        parser.error("--fps must be positive")

    if args.session:                       # ---- live T265
        if args.input or args.demo:
            parser.error("--session (live) cannot be combined with --input or --demo")
        return run_live(rest, args.session, args.settle)
    if rest:
        parser.error("unrecognized arguments: " + " ".join(rest)
                     + " (camera options need --session for live mode)")
    if args.demo:                          # ---- synthetic check
        args.input = args.input or REPO / "tmp" / "demo_t265.jsonl"
        args.labels = args.labels or REPO / "tmp" / "demo_t265_labels.csv"
        args.output_csv = args.output_csv or REPO / "tmp" / "demo_t265.csv"
        frames = make_demo(args.input, args.labels)
        print(f"DEMO: wrote {frames} synthetic frames to {args.input} "
              f"(checks the tool only, not accuracy)\n")
    elif args.input is None or args.output_csv is None:
        parser.error("choose a mode: --session NAME (live), --input + --output-csv "
                     "(offline) or --demo")
    if args.input.resolve() == args.output_csv.resolve():
        parser.error("--input and --output-csv must be different files")
    stats = evaluate(args.input, args.output_csv, args.labels, args.fps, args.settle)
    print_report(stats, args.settle)
    print(f"\nPer-frame details (finger values, reasons): {args.output_csv}")


if __name__ == "__main__":
    main()