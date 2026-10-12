"""Source-based port of the live 0.10-second return candidate relay."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import socket
import time
from types import SimpleNamespace

import numpy as np
from .calibrated_meta_swipe import CalibratedMetaWristSwingRecognizer


class SwipeRelaySession:
    """One calibration and return lifecycle per TCP connection."""
    def __init__(self, return_hold_s=.10):
        self.recognizer = CalibratedMetaWristSwingRecognizer(return_hold_s)
        self.context = {}
        self.recognizer.head_context = self.context
        self.previous = None
        self.segment = None

    def transform(self, record, payload):
        t = record['timestamp_s']
        if self.previous is not None and (
            t <= self.previous or t-self.previous > .25
            or record['segment_id'] != self.segment
        ):
            self.recognizer.reset()
        self.previous, self.segment = t, record['segment_id']
        self.context.update(valid=record.get('head_tracking_valid', False),
                            yaw_deg=record.get('head_yaw_tracking_deg', 0))
        points = record['landmarks_tracking_m']
        xyz = np.asarray([[p['x'], p['y'], p['z']] for p in points])*1000. if points else np.zeros((21, 3))
        feature = SimpleNamespace(
            segment_id=record['segment_id'], handedness=record['handedness'],
            hand_id=record['hand_id'], valid=record['valid'],
            coordinate_frame='quest_tracking', landmarks_world_mm=xyz, timestamp_s=t,
        )
        proposal = self.recognizer.update(feature)
        baseline = [e for e in payload['events'] if e['gesture'].startswith('swipe')]
        payload['events'] = [e for e in payload['events'] if not e['gesture'].startswith('swipe')]
        if proposal is not None and proposal.phase == 'completed':
            payload['events'].append(dict(
                event_id=1000000000+record['frame_id'], hand_id=record['hand_id'],
                gesture=proposal.gesture, timestamp_s=t, score=1.0,
                started_at_s=proposal.started_at_s,
            ))
        diagnostic = dict(frame_id=record['frame_id'], t=t,
                          state=self.recognizer.state, reason=self.recognizer.reason,
                          metrics=self.recognizer.metrics, baseline_swipes=baseline)
        return payload, diagnostic


def serve_connection(client, upstream, log=print, record_base=None, return_hold_s=.10):
    session = SwipeRelaySession(return_hold_s)
    count = valid = 0
    window = time.monotonic()
    client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    def output(suffix, mode):
        return open(str(record_base)+suffix, mode) if record_base else nullcontext(None)
    with client.makefile('rb') as incoming, upstream.makefile('rb') as replies, \
         output('-frames.jsonl', 'ab') as frames, output('-results.jsonl', 'ab') as results, \
         output('-diagnostics.jsonl', 'a') as diagnostics:
        for line in incoming:
            if frames:
                frames.write(line)
            upstream.sendall(line)
            response = replies.readline()
            if not response:
                break
            record = json.loads(line)
            payload, diagnostic = session.transform(record, json.loads(response))
            encoded = (json.dumps(payload, separators=(',', ':'))+'\n').encode()
            client.sendall(encoded)
            if results:
                results.write(encoded)
            if diagnostics:
                diagnostics.write(json.dumps(diagnostic)+'\n')
            for event in payload['events']:
                if event['gesture'].startswith('swipe'):
                    log(f"CANDIDATE_GESTURE: {event['gesture']} frame={record['frame_id']}")
            count += 1
            valid += int(record['valid'])
            if time.monotonic()-window >= 2:
                log(f'CANDIDATE_LIVE: frames={count} valid={valid} hz={count/(time.monotonic()-window):.1f} state={session.recognizer.state}')
                count = valid = 0
                window = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--upstream-port', type=int, default=8765)
    parser.add_argument('--return-hold', type=float, default=.10)
    parser.add_argument('--record-dir', type=Path, help='Optional local JSONL output directory')
    args = parser.parse_args()
    SwipeRelaySession(args.return_hold)  # Validate before accepting connections.
    base = None
    if args.record_dir:
        args.record_dir.mkdir(parents=True, exist_ok=True)
        base = args.record_dir/('gallery-return-'+time.strftime('%Y%m%d-%H%M%S'))
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', args.port))
        listener.listen(2)
        print(f'CANDIDATE_LISTENING: {args.port} -> {args.upstream_port}; return_hold_s={args.return_hold}', flush=True)
        while True:
            client, _ = listener.accept()
            with client:
                try:
                    with socket.create_connection(('127.0.0.1', args.upstream_port)) as upstream:
                        print('CANDIDATE_CONNECTED', flush=True)
                        serve_connection(client, upstream, lambda s: print(s, flush=True), base, args.return_hold)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    print(f'CANDIDATE_END: {type(error).__name__}: {error}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('CANDIDATE: stopped', flush=True)
