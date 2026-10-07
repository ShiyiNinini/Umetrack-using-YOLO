from __future__ import annotations
import unittest
from dataclasses import replace
import numpy as np
from lib.gestures.schema import HandSample, TrackingFrame
from lib.gestures.engine import GestureEngine
from lib.gestures.recognizers.swipe import SwipeConfig, SwipeRecognizer
from tools.replay_swipe import resolve_times


def sample(p, hand=0, valid=True, segment=0):
    points = np.tile(np.asarray(p,dtype=float)+[0,0,500],(21,1))
    points[8] += [30,0,0]
    points[17] -= [30,0,0]
    return HandSample(hand,'left' if hand==0 else 'right',segment,valid,points if valid else None)


def run_motion(axis=(1,0,0), speed=400, fps=30, config=None, two_hands=False):
    engine = GestureEngine((lambda:SwipeRecognizer(config),))
    events=[]
    for i in range(int(2.2*fps)):
        t=i/fps
        distance = min(max(t-.5,0)*speed,200)
        p=np.asarray(axis)*distance
        hands=[sample(p)]
        if two_hands:hands.append(sample(-p,1))
        events.extend(engine.update(TrackingFrame(i,t,tuple(hands))).events)
    return events


class SwipeTests(unittest.TestCase):
    def test_both_directions_and_frame_rates(self):
        for fps in (10,15,30,60):
            for sign in (-1,1):
                with self.subTest(fps=fps,sign=sign):
                    e=run_motion((sign,0,0),fps=fps)
                    self.assertEqual([x.gesture for x in e],['swipe_right' if sign>0 else 'swipe_left'])

    def test_slow_vertical_depth_diagonal_rejected(self):
        for axis,speed in (((1,0,0),70),((0,1,0),400),((0,0,1),400),((1,1,0),400),((1,0,1),400)):
            with self.subTest(axis=axis,speed=speed):self.assertEqual(run_motion(axis,speed),[])

    def test_sign_mapping_and_hand_independence(self):
        self.assertEqual(run_motion(config=replace(SwipeConfig(),right_axis_camera=(-1,0,0)))[0].gesture,'swipe_left')
        self.assertEqual({(e.hand_id,e.gesture) for e in run_motion(two_hands=True)}, {(0,'swipe_right'),(1,'swipe_left')})

    def test_jump_rejected(self):
        e=GestureEngine((SwipeRecognizer,));events=[]
        for i in range(60):
            p=[0 if i<20 else 1000,0,0]
            events.extend(e.update(TrackingFrame(i,i/30,(sample(p),))).events)
        self.assertEqual(events,[])

    def test_reset_on_loss_and_segment_change(self):
        for use_segment in (False,True):
            e=GestureEngine((SwipeRecognizer,));events=[]
            for i in range(40):
                x=0 if i<15 else (i-15)*10
                valid=use_segment or i!=19
                segment=int(use_segment and i>=19)
                events.extend(e.update(TrackingFrame(i,i/30,(sample([x,0,0],valid=valid,segment=segment),))).events)
            self.assertEqual(events,[])

    def test_immediate_fast_return_does_not_emit_opposite(self):
        e=GestureEngine((SwipeRecognizer,));events=[]
        for i in range(75):
            t=i/30
            x=0 if t<.5 else min((t-.5)*400,160) if t<.9 else max(160-(t-.9)*400,0)
            events.extend(e.update(TrackingFrame(i,t,(sample([x,0,0]),))).events)
        self.assertEqual([x.gesture for x in events],['swipe_right'])

    def test_second_swipe_after_stability(self):
        e=GestureEngine((SwipeRecognizer,));events=[]
        for i in range(120):
            t=i/30
            x=min(max(t-.5,0)*400,160)+min(max(t-2.5,0)*400,160)
            events.extend(e.update(TrackingFrame(i,t,(sample([x,0,0]),))).events)
        self.assertEqual([x.gesture for x in events],['swipe_right','swipe_right'])

    def test_invalid_config(self):
        for kw in ({'smoothing_tau_s':0},{'min_direction_consistency':2},{'right_axis_camera':(0,0,0)},{'min_duration_s':2}):
            with self.assertRaises(ValueError):SwipeConfig(**kw)

    def test_time_gap_cancels_pending_motion(self):
        engine = GestureEngine((SwipeRecognizer,))
        events = []
        for i in range(40):
            x = max(i-15, 0)*10
            t = i/30 + (1 if i >= 19 else 0)
            events.extend(engine.update(TrackingFrame(i,t,(sample([x,0,0]),))).events)
        self.assertEqual(events, [])

    def test_live_opt_in_and_registry(self):
        from run_yolo_obb_umetrack_realtime import build_parser
        from lib.gestures.registry import build_gesture_engine
        args = build_parser().parse_args(['--calibration','example.json','--swipe'])
        self.assertTrue(args.swipe)
        engine = build_gesture_engine(swipe_config=SwipeConfig())
        events = []
        for i in range(60):
            x = min(max(i/30-.5,0)*400,160)
            events.extend(engine.update(TrackingFrame(i,i/30,(sample([x,0,0]),))).events)
        self.assertEqual([e.gesture for e in events], ['swipe_right'])

    def test_estimated_time_explicit_and_preserves_frame_gaps(self):
        r=[{'frame_index':10},{'frame_index':13}]
        with self.assertRaises(ValueError):resolve_times(r)
        self.assertEqual(resolve_times(r,10),([0.,.3],'estimated_from_frame_index'))

    def test_recorded_and_mixed_times(self):
        r=[{'frame_index':0,'gestures':{'timestamp_s':2.}}, {'frame_index':1,'gestures':{'timestamp_s':2.1}}]
        self.assertEqual(resolve_times(r)[0],[2.,2.1])
        with self.assertRaises(ValueError):resolve_times(r,15)
        r[1]['gestures']={}
        with self.assertRaises(ValueError):resolve_times(r,15)
