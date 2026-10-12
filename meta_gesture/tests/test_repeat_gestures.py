import sys,unittest
from pathlib import Path
from meta_gesture import server as quest_live_server
from meta_gesture.tests.test_calibrated_swipe import CalibrationTests
from meta_gesture.tests.test_meta_click import ClickTests
from meta_gesture.calibrated_meta_swipe import CalibratedMetaWristSwingRecognizer

class RepeatTests(unittest.TestCase):
    feature=CalibrationTests.feature
    def swipe_trace(self,sign=1,endpoint=25,second=False,bounce=False,shape_loss=False):
        r=CalibratedMetaWristSwingRecognizer();events=[]
        for i in range(210):
            t=i/30
            delta=sign*min(max(t-1.6,0)*500,endpoint)
            if t>=3:delta-=sign*min((t-3)*500,endpoint+(25 if bounce else 0))
            if second and t>=4.5:delta=-sign*min((t-4.5)*500,35)
            p=r.update(self.feature(delta,t,closed=shape_loss and 2.5<=t<2.8))
            if p and p.phase=='completed':events.append(p.gesture)
        return events
    def test_small_endpoint_return_does_not_trigger_opposite(self):
        for sign in (-1,1):
            for endpoint in (25,29,35,50):
                self.assertEqual(self.swipe_trace(sign,endpoint),['swipe_right' if sign>0 else 'swipe_left'])
    def test_crossing_center_without_hold_does_not_rearm(self):
        for sign in (-1,1):self.assertEqual(len(self.swipe_trace(sign,bounce=True)),1)
    def test_shape_change_does_not_remove_return_lock(self):
        for sign in (-1,1):self.assertEqual(len(self.swipe_trace(sign,shape_loss=True)),1)
    def test_stable_center_allows_next_opposite_swipe(self):
        for sign in (-1,1):self.assertEqual(self.swipe_trace(sign,second=True),['swipe_right','swipe_left'] if sign>0 else ['swipe_left','swipe_right'])
    def test_head_pose_gap_interrupts_neutral_hold(self):
        r=CalibratedMetaWristSwingRecognizer();context={'valid':True,'yaw_deg':0.};r.head_context=context
        for i in range(100):
            t=i/30;context['valid']=not (3.05<=t<3.15)
            delta=min(max(t-1.6,0)*500,25) if t<3 else 0
            r.update(self.feature(delta,t))
        self.assertTrue(r.awaiting_neutral)
    def test_natural_return_offset_allows_both_next_directions(self):
        for sign in (-1,1):
            for offset in (-15,15):
                r=CalibratedMetaWristSwingRecognizer();events=[]
                for i in range(180):
                    t=i/30
                    angle=sign*min(max(t-1.6,0)*500,50)
                    if t>=3:angle=sign*50+(offset-sign*50)*min((t-3)*10,1)
                    if t>=4:angle=offset-sign*min((t-4)*500,35)
                    proposal=r.update(self.feature(angle,t))
                    if proposal:events.append(proposal.gesture)
                self.assertEqual(events,['swipe_right','swipe_left'] if sign>0 else ['swipe_left','swipe_right'])
    def test_held_small_endpoint_never_rearms(self):
        for sign in (-1,1):
            r=CalibratedMetaWristSwingRecognizer()
            for i in range(180):
                t=i/30;r.update(self.feature(sign*min(max(t-1.6,0)*500,25),t))
            self.assertTrue(r.awaiting_neutral)
    def test_verified_return_does_not_require_second_stable_hold(self):
        r=CalibratedMetaWristSwingRecognizer()
        for i in range(120):
            t=i/30
            angle=min(max(t-1.6,0)*500,50) if t<3 else 0
            r.update(self.feature(angle,t))
            if not r.awaiting_neutral and t>3:
                self.assertEqual(r.core.state,'READY')
                return
        self.fail('Did not rearm after stable return')
    def test_center_return_with_large_origin_difference_allows_next_swipe(self):
        for sign in (-1,1):
            r=CalibratedMetaWristSwingRecognizer();events=[]
            for i in range(200):
                t=i/30
                angle=sign*15*min(max(t-1.2,0)/.8,1)
                if t>=2.4:angle=sign*15-sign*min((t-2.4)*500,75)
                if t>=3.2:angle=-sign*60+sign*35*min((t-3.2)*10,1)
                if t>=4.2:angle=-sign*25+sign*min((t-4.2)*500,70)
                p=r.update(self.feature(angle,t))
                if p:events.append(p.gesture)
            self.assertEqual(events,['swipe_left','swipe_right'] if sign>0 else ['swipe_right','swipe_left'])
    def test_paused_return_to_center_does_not_emit_opposite(self):
        for sign in (-1,1):
            r=CalibratedMetaWristSwingRecognizer();events=[]
            for i in range(180):
                t=i/30;angle=sign*min(max(t-1.6,0)*500,50)
                if t>=2.5:angle=sign*20
                if t>=3.5:angle=sign*max(20-(t-3.5)*500,0)
                p=r.update(self.feature(angle,t))
                if p:events.append(p.gesture)
            self.assertEqual(events,['swipe_right' if sign>0 else 'swipe_left'])
    def test_sideways_startup_is_not_saved_as_neutral(self):
        r=CalibratedMetaWristSwingRecognizer();r.head_context={'valid':True,'yaw_deg':0.}
        for i in range(45):r.update(self.feature(-40,i/30))
        self.assertIsNone(r.reference_yaw_deg)
        for i in range(45,75):r.update(self.feature(12,i/30))
        self.assertAlmostEqual(r.reference_yaw_deg,12.)
    def test_sideways_startup_guard_rotates_with_head(self):
        for head in (-90,90,175):
            r=CalibratedMetaWristSwingRecognizer();r.head_context={'valid':True,'yaw_deg':head}
            for i in range(45):r.update(self.feature(head-40,i/30))
            self.assertIsNone(r.reference_yaw_deg)
            for i in range(45,75):r.update(self.feature(head+12,i/30))
            self.assertAlmostEqual(r.reference_yaw_deg,12.)
    def test_moderate_wrist_motion_can_accompany_rotation(self):
        r=CalibratedMetaWristSwingRecognizer();events=[]
        for i in range(90):
            t=i/30;angle=min(max(t-1.6,0)*500,35)
            p=r.update(self.feature(angle,t,wrist=70*angle/35))
            if p:events.append(p.gesture)
        self.assertEqual(events,['swipe_right'])
    def test_excessive_wrist_translation_remains_rejected(self):
        r=CalibratedMetaWristSwingRecognizer();events=[]
        for i in range(90):
            t=i/30;angle=min(max(t-1.6,0)*500,35)
            p=r.update(self.feature(angle,t,wrist=150*angle/35))
            if p:events.append(p.gesture)
        self.assertEqual(events,[])
    def test_return_overshoot_is_not_opposite_swipe(self):
        for sign in (-1,1):
            r=CalibratedMetaWristSwingRecognizer();events=[]
            for i in range(180):
                t=i/30;angle=sign*min(max(t-1.6,0)*500,50)
                if t>=2.5:angle=sign*20
                if t>=3.5:angle=sign*max(20-(t-3.5)*500,-13)
                p=r.update(self.feature(angle,t))
                if p:events.append(p.gesture)
            self.assertEqual(events,['swipe_right' if sign>0 else 'swipe_left'])
    def test_recovered_shifted_rest_rebases_and_allows_opposite(self):
        for sign in (-1,1):
            r=CalibratedMetaWristSwingRecognizer();events=[]
            for i in range(190):
                t=i/30;angle=sign*15*min(max(t-1.2,0)/.8,1)
                if t>=2.4:angle=sign*15+sign*min((t-2.4)*500,65)
                if t>=3.5:angle=sign*80-sign*45*min((t-3.5)*10,1)
                if t>=4.6:angle=sign*35-sign*min((t-4.6)*500,70)
                p=r.update(self.feature(angle,t))
                if p:events.append(p.gesture)
            self.assertEqual(events,['swipe_right','swipe_left'] if sign>0 else ['swipe_left','swipe_right'])
            self.assertAlmostEqual(r.reference_yaw_deg,sign*35)
    def test_held_endpoint_is_not_rebased(self):
        r=CalibratedMetaWristSwingRecognizer()
        for i in range(180):
            t=i/30;r.update(self.feature(min(max(t-1.6,0)*500,35),t))
        self.assertAlmostEqual(r.reference_yaw_deg,0.)
        self.assertTrue(r.awaiting_neutral)
    def test_incomplete_return_outside_band_does_not_rebase(self):
        r=CalibratedMetaWristSwingRecognizer()
        for i in range(180):
            t=i/30;angle=min(max(t-1.6,0)*500,50)
            if t>=3:angle=35
            r.update(self.feature(angle,t))
        self.assertAlmostEqual(r.reference_yaw_deg,0.)
        self.assertTrue(r.awaiting_neutral)
    def test_continuous_click_cycles(self):
        self.assertEqual(len(ClickTests().run_trace([.6]*7+([.1]*3+[.6]*5)*4)),4)
    def test_two_closed_samples_then_release_supports_repeated_clicks(self):
        self.assertEqual(len(ClickTests().run_trace([.6]*7+([.1]*2+[.6]*6)*4)),4)
    def test_held_pinched_is_not_repeated(self):
        self.assertEqual(len(ClickTests().run_trace([.6]*7+[.1]*3+[.6]*5+[.1]*30+[.6]*8)),1)

if __name__=='__main__':unittest.main()
