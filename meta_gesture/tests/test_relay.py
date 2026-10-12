import copy
import json
import math
import socket
import threading
import unittest

from meta_gesture.calibrated_meta_swipe import CalibratedMetaWristSwingRecognizer
from meta_gesture.relay import SwipeRelaySession, serve_connection as relay_connection
from meta_gesture.server import serve_connection as baseline_connection


def invalid_record(frame=1):
    return dict(schema_version='quest_hand_frame_v1', coordinate_units='m',
                coordinate_frame='quest_tracking', landmark_layout='umetrack_21',
                valid=False, tracked=False, hand_id=1, handedness='right',
                segment_id=1, frame_id=frame, timestamp_s=frame/30,
                landmarks_tracking_m=[], head_tracking_valid=False)


class RelayTests(unittest.TestCase):
    def test_live_profile_and_baseline_stay_separate(self):
        self.assertEqual(CalibratedMetaWristSwingRecognizer().return_hold_s, .20)
        self.assertEqual(SwipeRelaySession().recognizer.return_hold_s, .10)
        for value in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                SwipeRelaySession(value)

    def test_only_swipe_events_are_replaced(self):
        payload = dict(events=[dict(gesture='swipe_left'), dict(gesture='single_click')],
                       states=[dict(gesture='number_3')], tracking_valid=False)
        result, diagnostic = SwipeRelaySession().transform(invalid_record(), copy.deepcopy(payload))
        self.assertEqual(result['events'], [dict(gesture='single_click')])
        self.assertEqual(result['states'], payload['states'])
        self.assertFalse(result['tracking_valid'])
        self.assertEqual(diagnostic['baseline_swipes'], [dict(gesture='swipe_left')])

    def test_reconnect_owns_fresh_calibration(self):
        first = SwipeRelaySession()
        first.recognizer.reference_yaw_deg = 12
        self.assertIsNone(SwipeRelaySession().recognizer.reference_yaw_deg)

    def test_jsonl_through_both_services_with_fragmented_packets(self):
        errors = []
        listeners = []
        for _ in range(2):
            listener = socket.socket()
            listener.bind(('127.0.0.1', 0))
            listener.listen(1)
            listeners.append(listener)
        baseline, relay = listeners

        def run_baseline():
            try:
                with baseline, baseline.accept()[0] as client:
                    baseline_connection(client, lambda _: None)
            except Exception as error:
                errors.append(error)

        def run_relay():
            try:
                with relay, relay.accept()[0] as client, socket.create_connection(baseline.getsockname()) as upstream:
                    relay_connection(client, upstream, lambda _: None)
            except Exception as error:
                errors.append(error)

        address = relay.getsockname()
        workers = [threading.Thread(target=run_baseline, daemon=True),
                   threading.Thread(target=run_relay, daemon=True)]
        for worker in workers:
            worker.start()
        with socket.create_connection(address) as client:
            client.settimeout(3)
            with client.makefile('rb') as reader:
                for frame in range(1, 4):
                    data = (json.dumps(invalid_record(frame))+'\n').encode()
                    client.sendall(data[:11])
                    client.sendall(data[11:])
                    payload = json.loads(reader.readline())
                    self.assertEqual(payload['schema_version'], 'gesture_result_v1')
                    self.assertEqual(payload['frame_id'], frame)
                    self.assertFalse(payload['tracking_valid'])
                    self.assertEqual(payload['events'], [])
        for worker in workers:
            worker.join(3)
            self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])


if __name__ == '__main__':
    unittest.main()
