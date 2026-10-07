"""Local AR image demonstration. Default: simulated gestures; --live: T265."""
import argparse
import functools
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()
STOP = threading.Event()
STATE = dict(mode='simulation', status='Simulation ready', error=None, gestures=[], tracked=[], frame=None, updated=0, pointer=None, control_epoch=0, clicks=[], click_seq=0, swipes=[], swipe_seq=0)
JPEG = None
SWIPE_STATIC_HOLDOFF_S = 0.5

def publish(**changes):
    with LOCK:
        STATE.update(changes)

def right_pointer(result, width, height):
    """Accepted right hand, index TIP (UmeTrack index 1), left camera projection."""
    try:
        hands = result.diagnostics.get('hands', {})
        hand = hands.get('1', hands.get(1, {}))
        if not hand.get('tracked') or hand.get('suspect', True) or hand.get('lifecycle') != 'tracking':
            return None
        raw = hand.get('raw') or {}
        view = raw.get('0', raw.get(0, {}))
        if not view.get('visible', [])[1]:
            return None
        x, y = map(float, view['points'][1])
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height):
            return None
        return dict(x=x/width, y=y/height)
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def right_number_debug(result, classify_number, thumb_features):
    """Per-finger states for the right hand, so a live watcher can explain why it is not a number."""
    try:
        hands = result.diagnostics.get('hands', {})
        hand = hands.get('1', hands.get(1, {}))
        landmarks = hand.get('landmarks')
        if not hand.get('tracked') or landmarks is None:
            return None
        points = np.asarray(landmarks, dtype=float)
        decision = classify_number(points)
        thumb = thumb_features(points)
        # Number rule: thumb is "out" if angle >= 150 deg AND palm distance >= 0.80 palm widths.
        return dict(gesture=decision['gesture'], reason=decision['reason'],
                    fingers=decision['finger_states'], thumb_out=decision['thumb_out'],
                    thumb_palm_distance=round(float(thumb['thumb_palm_distance']), 3),
                    thumb_angle_deg=round(float(thumb['thumb_angle_deg']), 1))
    except (KeyError, TypeError, ValueError):
        return None


def left_thumb_debug(result, classify_thumb_pose, extract_geometry):
    """Thumb rule decision for the left (rotation) hand, so a test can explain a missed thumbs up/down."""
    try:
        hands = result.diagnostics.get('hands', {})
        hand = hands.get('0', hands.get(0, {}))
        landmarks = hand.get('landmarks')
        if not hand.get('tracked') or landmarks is None:
            return None
        points = np.asarray(landmarks, dtype=float)
        decision = classify_thumb_pose(points)
        scalars = extract_geometry(points)['scalars']
        # Thumbs rule: curled means curl >= 0.35 and extension ratio <= 0.80 (ThumbConfig).
        curls = {finger: [round(float(scalars[finger + '_curl']), 3),
                          round(float(scalars[finger + '_extension_ratio']), 3)]
                 for finger in ('index', 'middle', 'ring', 'pinky')}
        return dict(label=decision['raw_label'], reason=decision['reason'],
                    direction_cosine=round(float(decision['direction_cosine']), 3), curls=curls)
    except (KeyError, TypeError, ValueError):
        return None


def track(args):
    global JPEG
    try:
        repo = Path(args.repo).resolve()
        for name in ('run_yolo_obb_umetrack_realtime.py', args.calibration, args.model, args.swipe_config):
            if not (repo / name).is_file():
                raise FileNotFoundError(str(repo / name))
        sys.path.insert(0, str(repo))
        os.chdir(repo)  # Existing tracker resolves model assets from repository.
        import cv2
        import run_yolo_obb_umetrack_realtime as app
        from lib.gestures.recognizers.number import classify_number
        from lib.gestures.recognizers.finger_geometry import thumb_features
        from lib.gestures.thumb_math import classify_thumb_pose
        from lib.landmark_features.geometry import extract_features as extract_geometry
        original_process, original_loop, original_detector = app.process_frame, app.run_capture_loop, app.YoloObbDetector
        last_preview = [0.0]
        pending = {}
        last_control = [None]
        epoch = [0]
        static_seen = {}  # hand_id -> last time it held a number/thumbs pose
        def process(runtime, index, frame):
            if STOP.is_set():
                raise InterruptedError('Demo stopped')
            result = original_process(runtime, index, frame)
            pending.update(frame=result.frame_index,
                           tracked=[int(h) for h in result.tracked_hands],
                           pointer=right_pointer(result, frame.left.shape[1], frame.left.shape[0]),
                           number_debug=right_number_debug(result, classify_number, thumb_features),
                           thumb_debug=left_thumb_debug(result, classify_thumb_pose, extract_geometry))
            now = time.monotonic()
            if now - last_preview[0] >= .2:
                rendered = app._preview(frame, runtime, result, 0)
                # Left fisheye view with landmarks; capture is camera POV, not a rendered AR scene.
                left = rendered[:, :frame.left.shape[1]]
                ok, data = cv2.imencode('.jpg', cv2.resize(left, (424, 400)), [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    global JPEG
                    with LOCK:
                        JPEG = data.tobytes()
                last_preview[0] = now
            return result
        def callback(result):
            # Publish coordinates and classification from the SAME processed frame.
            pointer = pending.get('pointer') if pending.get('frame') == result.frame_id else None
            gestures = [s.__dict__ for s in result.states]
            # Clicks are one-frame events; keep a short numbered history so 20 Hz polling cannot miss them.
            new_clicks = [e for e in result.events if e.gesture == 'single_click']
            if new_clicks:
                with LOCK:
                    for event in new_clicks:
                        STATE['click_seq'] += 1
                        STATE['clicks'] = (STATE['clicks'] + [dict(seq=STATE['click_seq'], hand_id=int(event.hand_id))])[-10:]
            # Swipes are one-frame events too. Ignore a hand that held a number/thumbs pose within
            # 0.5 s: moving the cursor with "1" sideways must not also flip the gallery.
            for state in result.states:
                static_seen[state.hand_id] = result.timestamp_s
            new_swipes = [e for e in result.events if e.gesture in ('swipe_left', 'swipe_right')
                          and result.timestamp_s - static_seen.get(e.hand_id, -math.inf) > SWIPE_STATIC_HOLDOFF_S]
            if new_swipes:
                with LOCK:
                    for event in new_swipes:
                        STATE['swipe_seq'] += 1
                        STATE['swipes'] = (STATE['swipes'] + [dict(seq=STATE['swipe_seq'], hand_id=int(event.hand_id),
                                                                   gesture=event.gesture)])[-10:]
            right = tuple(s.gesture for s in result.states if s.hand_id == 1)
            control = (right, pointer is not None)
            if control != last_control[0]:
                epoch[0] += 1
                last_control[0] = control
            publish(status='Tracking active', gestures=gestures,
                    tracked=pending.get('tracked', []), pointer=pointer, control_epoch=epoch[0],
                    number_debug=pending.get('number_debug') if pending.get('frame') == result.frame_id else None,
                    thumb_debug=pending.get('thumb_debug') if pending.get('frame') == result.frame_id else None,
                    frame=result.frame_id, updated=time.monotonic())
        def loop(capture, runtime, **kwargs):
            kwargs['on_gesture_result'] = callback
            return original_loop(capture, runtime, **kwargs)
        try:
            app.process_frame = process
            app.run_capture_loop = loop
            app.YoloObbDetector = functools.partial(original_detector, device=args.device)
            app.main(['--calibration', str(repo / args.calibration), '--yolo-model', str(repo / args.model), '--gestures',
                      '--swipe', '--swipe-config', str(repo / args.swipe_config)])
        finally:
            app.process_frame, app.run_capture_loop, app.YoloObbDetector = original_process, original_loop, original_detector
    except Exception as exc:
        publish(status='Tracking stopped' if STOP.is_set() else 'Camera unavailable', error=str(exc), gestures=[], pointer=None, tracked=[])

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/api/state':
            with LOCK:
                result = dict(STATE)
            result['stale'] = result['mode'] == 'live' and time.monotonic()-result['updated'] > .35
            if result['stale']:
                result['gestures'] = []
                result['pointer'] = None
                result['number_debug'] = None
                result['thumb_debug'] = None
            data, kind = json.dumps(result).encode(), 'application/json'
        elif path == '/api/preview.jpg':
            with LOCK:
                data = JPEG
            if data is None:
                self.send_error(404); return
            kind = 'image/jpeg'
        elif path in ('/', '/index.html', '/style.css', '/app.js', '/controls.js'):
            file = ROOT / ('index.html' if path == '/' else path[1:])
            data = file.read_bytes()
            kind = {'.html':'text/html; charset=utf-8', '.css':'text/css', '.js':'text/javascript'}[file.suffix]
        else:
            self.send_error(404); return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live', action='store_true')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--repo', default=str(ROOT.parents[1]))
    p.add_argument('--calibration', default='t265_calibration.json')
    p.add_argument('--model', default='models/fine2.pt')
    p.add_argument('--device', default='0')
    p.add_argument('--swipe-config', default='configs/swipe_experimental.json')
    args = p.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    worker = None
    if args.live:
        publish(mode='live', status='Starting T265 and models')
        worker = threading.Thread(target=track, args=(args,), daemon=True)
        worker.start()
    print(f'Open http://127.0.0.1:{args.port} | {"LIVE T265" if args.live else "SIMULATION"} | Ctrl+C stops', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STOP.set()
        server.server_close()
        if worker:
            worker.join(timeout=5)

if __name__ == '__main__':
    main()
