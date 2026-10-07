"""Live readout of what the AR demo server recognises: tracked hands, gestures and pinch clicks.

Run while demos/ar-image-demo/server.py --live is running:
    python tools/watch_gestures.py [--port 8766]
"""
import argparse
import json
import time
import urllib.request

HANDS = {0: "LEFT", 1: "RIGHT"}
WANT_FOR_1 = {"index": "extended", "middle": "curled", "ring": "curled", "pinky": "curled"}


def number_one_hint(debug):
    """Plain-language reason why the right hand is not read as "1"."""
    if not debug:
        return ""
    if debug.get("gesture") == "number_1":
        return "right hand reads as 1"
    tips = []
    if debug.get("thumb_out"):
        tips.append("tuck your thumb in")
    for finger, want in WANT_FOR_1.items():
        state = debug.get("fingers", {}).get(finger)
        if state == want:
            continue
        if want == "extended":
            tips.append("straighten your index finger fully")
        else:
            tips.append(f"curl your {finger} finger {'fully' if state == 'ambiguous' else 'down'}")
    return "not 1 -> " + (", ".join(tips) or debug.get("reason", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/api/state"
    print(f"Watching {url}  (Ctrl+C to stop)\n")
    last_line, last_seq = None, None
    while True:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                state = json.load(response)
        except OSError:
            line = "Server not reachable - is the live demo running?"
        else:
            seq = state.get("click_seq", 0)
            if last_seq is not None and seq > last_seq:
                for click in state.get("clicks", []):
                    if click["seq"] > last_seq:
                        print(f"\n   >>> CLICK #{click['seq']} from {HANDS.get(click['hand_id'], click['hand_id'])} hand <<<\n", flush=True)
            last_seq = seq
            tracked = ", ".join(HANDS.get(h, str(h)) for h in state.get("tracked", [])) or "none"
            gestures = ", ".join(f"{HANDS.get(g['hand_id'], g['hand_id'])}={g['gesture']}"
                                 for g in state.get("gestures", [])) or "-"
            line = f"hands tracked: {tracked:12} | gestures: {gestures:30} | clicks so far: {seq}"
            hint = number_one_hint(state.get("number_debug"))
            if hint:
                line += f" | {hint}"
        if line != last_line:
            print(time.strftime("%H:%M:%S"), line, flush=True)
            last_line = line
        time.sleep(0.05)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
