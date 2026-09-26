"""Interface contracts only: synthetic coordinates, no recognition accuracy claim."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lib.gestures.engine import GestureEngine
from lib.gestures.schema import GestureProposal, HandSample, TrackingFrame
from lib.gestures.tracking_adapter import TrackingAdapter


def points(offset=0.0):
    p = np.zeros((21, 3))
    p[8] = [30, 20, 0]
    p[17] = [-30, 20, 0]
    p[20] = [0, 20, 0]
    return p + np.array([offset, 0, 500])


def sample(hand=0, segment=0, valid=True, offset=0):
    return HandSample(hand, "left" if hand == 0 else "right", segment, valid,
                      points(offset) if valid else None)


def frame(index, *hands, time=None):
    return TrackingFrame(index, index * 0.05 if time is None else time, hands)


class Recorder:
    def __init__(self, proposal=None):
        self.received = []
        self.resets = 0
        self.proposal = proposal

    def update(self, features):
        self.received.append(features)
        return self.proposal

    def reset(self):
        self.resets += 1


class GestureInterfaceTests(unittest.TestCase):
    def make_engine(self, proposal=None):
        instances = []
        def factory():
            item = Recorder(proposal)
            instances.append(item)
            return item
        return GestureEngine((factory,)), instances

    def test_factories_once_per_hand_and_separate_motion(self):
        engine, instances = self.make_engine()
        engine.update(frame(0, sample(0), sample(1, offset=100)))
        engine.update(frame(1, sample(0, offset=10), sample(1, offset=100)))
        self.assertEqual(len(instances), 2)
        np.testing.assert_allclose(instances[0].received[-1].palm_velocity_world_mm_s, [200, 0, 0])
        np.testing.assert_allclose(instances[1].received[-1].palm_velocity_world_mm_s, [0, 0, 0])
        np.testing.assert_allclose(instances[0].received[0].landmarks_normalized,
                                   instances[0].received[1].landmarks_normalized)
        self.assertFalse(instances[0].received[0].landmarks_world_mm.flags.writeable)

    def test_missing_invalid_segment_and_time_gap_reset(self):
        for next_sample, next_time in ((None, 0.05), (sample(valid=False), 0.05),
                                      (sample(segment=1), 0.05), (sample(), 0.5)):
            with self.subTest(next_sample=next_sample, next_time=next_time):
                engine, instances = self.make_engine()
                engine.update(frame(0, sample()))
                engine.update(frame(1, *(() if next_sample is None else (next_sample,)), time=next_time))
                self.assertEqual(instances[0].resets, 1)
                if next_sample is not None and next_sample.valid:
                    self.assertIsNone(instances[-1].received[0].palm_velocity_world_mm_s)

    def test_static_and_dynamic_coexist_and_completed_is_edge_triggered(self):
        static = Recorder(GestureProposal("number_1", "static", "active"))
        dynamic = Recorder(GestureProposal("single_click", "dynamic", "completed"))
        engine = GestureEngine((lambda: static, lambda: dynamic))
        first = engine.update(frame(0, sample()))
        self.assertEqual(first.states[0].gesture, "number_1")
        self.assertEqual(len(first.events), 1)
        self.assertEqual(len(engine.update(frame(1, sample())).events), 0)
        dynamic.proposal = None
        engine.update(frame(2, sample()))
        dynamic.proposal = GestureProposal("single_click", "dynamic", "completed")
        second = engine.update(frame(3, sample()))
        self.assertGreater(second.events[0].event_id, first.events[0].event_id)
        engine.reset()
        third = engine.update(frame(0, sample()))
        self.assertGreater(third.events[0].event_id, second.events[0].event_id)
        json.dumps(third.to_jsonable(), allow_nan=False)

    def test_conflicting_categories_suppress_outputs(self):
        engine = GestureEngine(tuple(
            lambda p=p: Recorder(p) for p in (
                GestureProposal("number_1", "static", "active"),
                GestureProposal("thumbs_up", "static", "active"),
                GestureProposal("swipe_left", "dynamic", "completed"),
                GestureProposal("single_click", "dynamic", "completed"),
            )))
        result = engine.update(frame(0, sample()))
        self.assertEqual(result.states, ())
        self.assertEqual(result.events, ())

    def test_reject_timestamp_layout_duplicate_hands_and_bad_proposals(self):
        engine = GestureEngine()
        engine.update(frame(0))
        with self.assertRaises(ValueError):
            engine.update(frame(1, time=0))
        with self.assertRaises(ValueError):
            GestureEngine().update(TrackingFrame(0, 0, (), landmark_layout="mediapipe_21"))
        with self.assertRaises(ValueError):
            GestureEngine().update(frame(0, sample(), sample()))
        engine, _ = self.make_engine(GestureProposal("single_click", "static", "active"))
        with self.assertRaises(ValueError):
            engine.update(frame(0, sample()))

    def test_adapter_rejects_suspect_and_malformed_and_segments_recovery(self):
        adapter = TrackingAdapter()
        item = dict(tracked=True, lifecycle="tracking", suspect=False, landmarks=points().tolist())
        result = SimpleNamespace(frame_index=0, diagnostics={"hands": {"0": item}})
        accepted = adapter.from_result(result, timestamp_s=1).hands[0]
        self.assertTrue(accepted.valid)
        item["suspect"] = True
        rejected = adapter.from_result(result, timestamp_s=2).hands[0]
        self.assertFalse(rejected.valid)
        self.assertGreater(rejected.segment_id, accepted.segment_id)
        item["suspect"] = False
        item["landmarks"] = [[float("nan")]*3]*21
        self.assertFalse(adapter.from_result(result, timestamp_s=3).hands[0].valid)

    def test_realtime_hook_uses_capture_time_and_serializes_result(self):
        from run_yolo_obb_umetrack_realtime import run_capture_loop
        from run_yolo_obb_umetrack_replay import FrameResult
        class Capture:
            closed = False
            def frames(self):
                yield SimpleNamespace(left=np.zeros((800, 848), np.uint8),
                                      right=np.zeros((800, 848), np.uint8),
                                      left_time=10.0, right_time=10.002)
            def close(self):
                self.closed = True
        capture = Capture()
        observed = []
        result = FrameResult(0, False, diagnostics={"hands": {}})
        with patch("run_yolo_obb_umetrack_realtime.process_frame", return_value=result), contextlib.redirect_stdout(io.StringIO()):
            records = run_capture_loop(capture, object(), gesture_engine=GestureEngine(),
                                       on_gesture_result=observed.append, json_output=True)
        self.assertTrue(capture.closed)
        self.assertAlmostEqual(observed[0].timestamp_s, 10.001)
        self.assertEqual(records[0]["gestures"]["events"], [])

    def test_realtime_callback_failure_closes_capture(self):
        from run_yolo_obb_umetrack_realtime import run_capture_loop
        from run_yolo_obb_umetrack_replay import FrameResult
        capture = SimpleNamespace(
            frames=lambda: iter([SimpleNamespace(
                left=np.zeros((800, 848), np.uint8), right=np.zeros((800, 848), np.uint8),
                left_time=1.0, right_time=1.0)]),
            close=lambda: closed.append(True),
        )
        closed = []
        def callback(result):
            raise RuntimeError("consumer failed")
        with patch("run_yolo_obb_umetrack_realtime.process_frame", return_value=FrameResult(0, False)):
            with self.assertRaisesRegex(RuntimeError, "consumer failed"):
                run_capture_loop(capture, object(), gesture_engine=GestureEngine(),
                                 on_gesture_result=callback)
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
