"""Adapt Quest recordings to existing UmeTrack gesture contracts, without axis changes."""
import json
import math
from pathlib import Path
import numpy as np
from meta_gesture.core.schema import HandSample, TrackingFrame


def xyz_array(values):
    points = np.asarray([[p['x'], p['y'], p['z']] for p in values], dtype=np.float64)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError('expected finite 21x3 joint positions')
    return points


def to_tracking_frame(record):
    expected = {'schema_version': 'quest_hand_frame_v1', 'coordinate_units': 'm',
                'coordinate_frame': 'quest_tracking', 'landmark_layout': 'umetrack_21'}
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f'unsupported {key}: {record.get(key)!r}')
    if type(record.get('valid')) is not bool or type(record.get('tracked')) is not bool:
        raise ValueError('valid and tracked must be booleans')
    if record['valid'] and not record['tracked']:
        raise ValueError('a valid frame must be tracked')
    # Invalid frames deliberately discard any supplied coordinate arrays.
    points = xyz_array(record['landmarks_tracking_m']) * 1000.0 if record['valid'] else None
    sample = HandSample(hand_id=record['hand_id'], handedness=record['handedness'],
                        segment_id=record['segment_id'], valid=record['valid'],
                        landmarks_world_mm=points)
    return TrackingFrame(frame_id=record['frame_id'], timestamp_s=record['timestamp_s'],
                         hands=(sample,), coordinate_frame='quest_tracking',
                         landmark_layout='umetrack_21')


def read_records(path, *, allow_partial_tail=False, skipped_lines=None):
    path = Path(path)
    size = path.stat().st_size
    with path.open('rb') as stream:
        number = 0
        while True:
            line = stream.readline()
            if not line:
                break
            number += 1
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if allow_partial_tail and not line.endswith(b'\n') and stream.tell() == size:
                    if skipped_lines is not None:
                        skipped_lines.append(number)
                    break
                raise ValueError(f'invalid JSON at line {number}') from error
            yield record
