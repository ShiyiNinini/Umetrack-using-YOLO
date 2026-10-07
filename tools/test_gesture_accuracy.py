"""Guided accuracy test for every demo gesture, with a confusion table.

Run while demos/ar-image-demo/server.py --live is running:
    python tools/test_gesture_accuracy.py [--port 8766] [--seconds 15] [--pinches 10] [--only number_1,thumbs_down]

For each prompted gesture it records what the server reports for the target hand and counts:
correct, confused with another gesture, or nothing. A relaxed-hands step and the click counter
measure false detections. The first second of each step is skipped (reaction + hold time).
Results are printed and saved to stability_results/.
"""
import argparse
import collections
import json
import time
import urllib.request
from pathlib import Path

LEFT, RIGHT = 0, 1
HANDS = {LEFT: "left", RIGHT: "right"}
SETTLE_S = 1.0

# (key, target hand, expected gesture or None, instruction)
STEPS = (
    ("number_1", RIGHT, "number_1", "RIGHT hand '1': index straight, other fingers curled, thumb tucked. Side of hand to camera."),
    ("number_2", RIGHT, "number_2", "RIGHT hand '2': index + middle straight, others curled, thumb tucked."),
    ("number_3", RIGHT, "number_3", "RIGHT hand '3': index + middle + ring straight, pinky curled, thumb tucked."),
    ("thumbs_up", LEFT, "thumbs_up", "LEFT hand THUMBS UP: tight fist, thumb straight up."),
    ("thumbs_down", LEFT, "thumbs_down", "LEFT hand THUMBS DOWN: tight fist (pinky too!), thumb straight down."),
    ("relaxed", None, None, "BOTH hands relaxed and open, moving naturally. Do NOT make any gesture."),
    ("pinch", RIGHT, "click", "RIGHT hand PINCH CLICKS: open hand, quick thumb+index tap and release."),
)


def fetch(url):
    with urllib.request.urlopen(url, timeout=1) as response:
        return json.load(response)


def record(url, seconds):
    rows, last_frame, start = [], None, time.time()
    while time.time() < start + seconds:
        try:
            state = fetch(url)
        except OSError:
            time.sleep(0.2)
            continue
        if state.get("frame") != last_frame and not state.get("stale"):
            last_frame = state.get("frame")
            rows.append(dict(t=time.time() - start, tracked=state.get("tracked") or [],
                             gestures=[(g["hand_id"], g["gesture"]) for g in state.get("gestures", [])],
                             click_seq=state.get("click_seq", 0),
                             number_debug=state.get("number_debug"), thumb_debug=state.get("thumb_debug")))
        print(f"\r  recording... {max(0, start + seconds - time.time()):4.1f}s left ", end="", flush=True)
        time.sleep(0.02)
    print()
    return rows


def median_curls(debugs):
    """Median finger curl on missed thumbs frames (thumbs rule needs curl >= 0.35)."""
    curls = [d["curls"] for d in debugs if d.get("curls")]
    if not curls:
        return None
    return {f: round(sorted(c[f][0] for c in curls)[len(curls) // 2], 2) for f in ("index", "middle", "ring", "pinky")}


def thumb_distances(rows):
    """Right-hand thumb-to-palm distance (palm widths); the number rule calls >= 0.80 "out"."""
    values = sorted(r["number_debug"]["thumb_palm_distance"] for r in rows
                    if r.get("number_debug") and "thumb_palm_distance" in r["number_debug"])
    if not values:
        return None
    pick = lambda q: round(values[min(len(values) - 1, int(q * len(values)))], 2)
    return dict(p10=pick(.1), median=pick(.5), p90=pick(.9))


def score(rows, hand, expected):
    clicks = rows[-1]["click_seq"] - rows[0]["click_seq"] if rows else 0
    rows = [r for r in rows if r["t"] >= SETTLE_S]
    if hand is None:  # relaxed: any gesture on any tracked hand is a false detection
        tracked = [r for r in rows if r["tracked"]]
        seen = collections.Counter(f"{HANDS.get(h, h)} {g}" for r in tracked for h, g in r["gestures"])
        false_frames = sum(bool(r["gestures"]) for r in tracked)
        return dict(tracked_frames=len(tracked), false_gesture_pct=round(100 * false_frames / max(1, len(tracked))),
                    false_gestures=dict(seen), false_clicks=clicks)
    tracked = [r for r in rows if hand in r["tracked"]]
    outcome = collections.Counter()
    for r in tracked:
        labels = [g for h, g in r["gestures"] if h == hand]
        outcome[labels[0] if labels else "nothing"] += 1
    # Why the rule rejected the pose on frames where the expected gesture was missing.
    debug_key = "number_debug" if expected and expected.startswith("number") else "thumb_debug"
    missed = [r[debug_key] for r in tracked if r.get(debug_key)
              and expected not in [g for h, g in r["gestures"] if h == hand]]
    reasons = collections.Counter(d["reason"] for d in missed).most_common(4)
    result = dict(tracked_pct=round(100 * len(tracked) / max(1, len(rows))),
                  miss_reasons=reasons,
                  miss_median_curl=median_curls(missed),
                  thumb_palm_distance=thumb_distances(tracked),
                  outcomes={k: round(100 * v / max(1, len(tracked))) for k, v in outcome.most_common()},
                  clicks=clicks)
    if expected != "click":
        result["correct_pct"] = result["outcomes"].get(expected, 0)
        result["wrong_gesture_pct"] = sum(v for k, v in result["outcomes"].items() if k not in (expected, "nothing"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--pinches", type=int, default=10)
    parser.add_argument("--only", default="", help="comma-separated step names to run, e.g. number_1,thumbs_down")
    args = parser.parse_args()
    only = {name.strip() for name in args.only.split(",") if name.strip()}
    url = f"http://127.0.0.1:{args.port}/api/state"
    try:
        state = fetch(url)
    except OSError:
        print(f"Cannot reach {url}. Start the live server first (in another terminal).")
        return 1
    if state.get("mode") != "live":
        print("Server is in simulation mode. Start it with --live.")
        return 1

    print("Gesture accuracy test. Hold each gesture steadily for the whole step.")
    results, raw = {}, {}
    steps = [step for step in STEPS if not only or step[0] in only]
    for key, hand, expected, text in steps:
        seconds = args.seconds
        if key == "pinch":
            text += f" Do exactly {args.pinches}, about 1 s apart."
            seconds = max(seconds, args.pinches * 2 + 5)
        print(f"\n== {key.upper()}: {text}")
        input("   Get into position, then press Enter...")
        for remaining in (3, 2, 1):
            print(f"\r  starting in {remaining} ", end="", flush=True)
            time.sleep(1)
        print()
        raw[key] = record(url, seconds)
        results[key] = r = score(raw[key], hand, expected)
        if key == "relaxed":
            print(f"   false gestures in {r['false_gesture_pct']}% of frames {r['false_gestures']} | false clicks {r['false_clicks']}")
        elif key == "pinch":
            print(f"   clicks {r['clicks']} of {args.pinches} | right hand tracked {r['tracked_pct']}%")
        else:
            print(f"   correct {r['correct_pct']}% | wrong gesture {r['wrong_gesture_pct']}% | "
                  f"tracked {r['tracked_pct']}% | {r['outcomes']} | stray clicks {r['clicks']}")
            if r["miss_reasons"]:
                print(f"   when missed, the rule said: {r['miss_reasons']}")
            if r.get("thumb_palm_distance"):
                print(f"   thumb-to-palm distance (counts as 'out' at >= 0.80): {r['thumb_palm_distance']}")
            if r.get("miss_median_curl"):
                print(f"   finger curl when missed (needs >= 0.35): {r['miss_median_curl']}")

    print("\n== ACCURACY SUMMARY")
    print(f"{'gesture':12} {'correct':>8} {'wrong':>6} {'tracked':>8}  stray clicks  read as")
    stray = 0
    for key, hand, expected, _ in steps:
        if key in ("relaxed", "pinch"):
            continue
        r = results[key]
        stray += r["clicks"]
        print(f"{key:12} {r['correct_pct']:>7}% {r['wrong_gesture_pct']:>5}% {r['tracked_pct']:>7}%  {r['clicks']:>12}  {r['outcomes']}")
    if "relaxed" in results:
        r = results["relaxed"]
        stray += r["false_clicks"]
        print(f"{'relaxed':12} false gestures {r['false_gesture_pct']}% {r['false_gestures']} | false clicks {r['false_clicks']}")
    if "pinch" in results:
        print(f"{'pinch':12} clicks {results['pinch']['clicks']} of {args.pinches}")
    print(f"stray clicks during non-pinch steps: {stray}")

    out_dir = Path(__file__).resolve().parents[1] / "stability_results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"accuracy_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(dict(summary=results, raw=raw), indent=1))
    print(f"\nSaved results to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
