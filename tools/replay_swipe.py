#!/usr/bin/env python3
"""Replay saved tracking diagnostics; estimated time requires explicit opt-in."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.gestures.tracking_adapter import TrackingAdapter
from lib.gestures.engine import GestureEngine
from lib.gestures.recognizers.swipe import SwipeConfig, SwipeRecognizer


def resolve_times(records, assumed_fps=None):
    ids = [r['frame_index'] for r in records]
    if not ids or any(type(i) is not int or i < 0 for i in ids) or any(b <= a for a,b in zip(ids,ids[1:])):
        raise ValueError('frame_index must be nonnegative and strictly increasing')
    stamps = [r.get('timestamp_s', r.get('gestures', {}).get('timestamp_s')) for r in records]
    if all(t is not None for t in stamps):
        if assumed_fps is not None:
            raise ValueError('timestamps already exist; do not override them with assumed FPS')
        mode = 'recorded_timestamp'
    elif any(t is not None for t in stamps):
        raise ValueError('partially missing timestamps; refusing to mix clock sources')
    else:
        if assumed_fps is None or not math.isfinite(assumed_fps) or assumed_fps <= 0:
            raise ValueError('no timestamps: explicitly supply --assume-fps for exploratory estimated timing')
        stamps = [(i-ids[0])/assumed_fps for i in ids]
        mode = 'estimated_from_frame_index'
    if (any(isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) for t in stamps)
            or any(b <= a for a,b in zip(stamps,stamps[1:]))):
        raise ValueError('timestamps must be finite and strictly increasing')
    return stamps, mode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--assume-fps', type=float)
    parser.add_argument('--motion-mode', choices=('palm20', 'median5'))
    args = parser.parse_args(argv)
    config = SwipeConfig.load(args.config)
    if args.motion_mode:
        config = replace(config, motion_mode=args.motion_mode)
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    times, mode = resolve_times(records, args.assume_fps)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    instances = []
    def factory():
        recognizer = SwipeRecognizer(config)
        instances.append(recognizer)
        return recognizer
    engine = GestureEngine((factory,), max_gap_s=config.max_gap_s, bridge_s=config.dropout_bridge_s)
    adapter = TrackingAdapter()
    events, valid_counts = [], {0:0,1:0}
    with (args.output_dir/'frame_results.jsonl').open('w') as out:
        for record, timestamp in zip(records,times):
            frame = adapter.from_result(SimpleNamespace(frame_index=record['frame_index'], diagnostics=record['diagnostics']), timestamp_s=timestamp)
            for hand in frame.hands:
                valid_counts[hand.hand_id] += int(hand.valid)
            result = engine.update(frame)
            item = result.to_jsonable()
            item['timing_mode'] = mode
            item['debug'] = {str(rec.identity[0]):dict(state=rec.state, reason=rec.reason, metrics=rec.metrics)
                             for rec in instances if rec.identity is not None}
            # Reset instances lose identity; retain only live instances to bound memory.
            instances[:] = [rec for rec in instances if rec.identity is not None]
            out.write(json.dumps(item, allow_nan=False)+'\n')
            for event in item['events']:
                events.append(dict(event,frame_index=record['frame_index'], timing_mode=mode))
    (args.output_dir/'events.jsonl').write_text(''.join(json.dumps(e,allow_nan=False)+'\n' for e in events))
    summary = {'input':str(args.input.resolve()), 'input_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),
               'frames':len(records),'timing_mode':mode,'assumed_fps':args.assume_fps,
               'timeline_span_s':times[-1]-times[0], 'config':asdict(config), 'valid_frames':valid_counts,
               'event_count':len(events),'events':events,
               'limitations':['Experimental thresholds; no ground truth or measured accuracy.',
                 'Stationary head assumed. Camera +X assumed user right unless configured otherwise.',
                 'Tracker slot identity may be wrong. Rule score is not calibrated probability.',
                 'Estimated timing, when used, is NOT measured capture duration or trigger latency.']}
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'output':str(args.output_dir),'timing_mode':mode,'frames':len(records),'event_count':len(events)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
