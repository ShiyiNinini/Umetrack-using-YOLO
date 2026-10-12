from meta_gesture.tests import test_calibrated_swipe as fixtures_module
from meta_gesture.calibrated_meta_swipe import CalibratedMetaWristSwingRecognizer
import unittest

class HeadRelativeTests(unittest.TestCase):
 feature=fixtures_module.CalibrationTests.feature
 def test_turn_then_both_directions_without_recalibration(self):
  for turn in (90,-90,180):
   for sign in (-1,1):
    r=CalibratedMetaWristSwingRecognizer();context={'valid':True,'yaw_deg':0.};r.head_context=context;events=[]
    for i in range(180):
     t=i/30;head=turn*min(max(t-1.6,0)/1.,1);context['yaw_deg']=head
     swing=sign*min(max(t-3.5,0)*900,35)
     p=r.update(self.feature(12+head+swing,t))
     if p and p.phase=='completed':events.append(p.gesture)
    self.assertEqual(events,['swipe_left' if sign<0 else 'swipe_right'])
    self.assertAlmostEqual(r.reference_yaw_deg,12.)
 def test_head_turn_alone_does_not_trigger(self):
  r=CalibratedMetaWristSwingRecognizer();context={'valid':True,'yaw_deg':0.};r.head_context=context;events=[]
  for i in range(150):
   t=i/30;context['yaw_deg']=90*min(max(t-1.6,0),1)
   p=r.update(self.feature(12+context['yaw_deg'],t))
   if p and p.phase=='completed':events.append(p.gesture)
  self.assertEqual(events,[])
 def test_missing_head_blocks_swipe(self):
  r=CalibratedMetaWristSwingRecognizer();r.head_context={'valid':False};events=[]
  for i in range(100):
   p=r.update(self.feature(min(max(i/30-1.6,0)*900,35),i/30))
   if p:events.append(p)
  self.assertEqual(events,[]);self.assertEqual(r.reason,'head_pose_unavailable')
 def test_wrapping_head_yaw_preserves_direction(self):
  for sign in (-1,1):
   r=CalibratedMetaWristSwingRecognizer();context={'valid':True,'yaw_deg':170.};r.head_context=context;events=[]
   for i in range(180):
    t=i/30;head=170+40*min(max(t-1.6,0),1);context['yaw_deg']=(head+180)%360-180
    swing=sign*min(max(t-3.5,0)*900,35)
    p=r.update(self.feature(head+12+swing,t))
    if p and p.phase=='completed':events.append(p.gesture)
   self.assertEqual(events,['swipe_left' if sign<0 else 'swipe_right'])
 def test_turn_head_while_hand_stays_fixed_is_not_swipe(self):
  for speed in (30,90):
   r=CalibratedMetaWristSwingRecognizer();context={'valid':True,'yaw_deg':0.};r.head_context=context;events=[]
   for i in range(180):
    t=i/30;context['yaw_deg']=min(max(t-1.6,0)*speed,90)
    p=r.update(self.feature(12,t))
    if p and p.phase=='completed':events.append(p.gesture)
   self.assertEqual(events,[])
 def test_head_loss_cancels_motion_and_recovers(self):
  r=CalibratedMetaWristSwingRecognizer();context={'valid':True,'yaw_deg':0.};r.head_context=context;events=[]
  for i in range(120):
   t=i/30;context['valid']=not (1.6<=t<2.0)
   yaw=12 if t<2.7 else 12+min((t-2.7)*900,35)
   p=r.update(self.feature(yaw,t))
   if p and p.phase=='completed':events.append(p.gesture)
  self.assertEqual(events,['swipe_right']);self.assertAlmostEqual(r.reference_yaw_deg,12.)

if __name__=='__main__':unittest.main()
