import sys,unittest,numpy as np
from pathlib import Path
from meta_gesture import server as quest_live_server
from meta_gesture.calibrated_meta_swipe import CalibratedMetaWristSwingRecognizer
from meta_gesture.core.schema import HandSample
from meta_gesture.core.features import extract_features
from meta_gesture.tests.fixtures import synthetic_hand

class CalibrationTests(unittest.TestCase):
 def feature(self,yaw,t,closed=False,wrist=0):
  p=synthetic_hand(thumb='tucked',**({'index':'curled','middle':'curled','ring':'curled','pinky':'curled'} if closed else {}))
  p=p@np.array([[0,0,1],[1,0,0],[0,1,0]]).T
  a=np.radians(yaw);c=np.cos(a);s=np.sin(a);p=p@np.array([[c,0,s],[0,1,0],[-s,0,c]]).T+[wrist,0,500]
  return extract_features(HandSample(1,'right',1,True,p),t,coordinate_frame='quest_tracking')
 def test_both_directions_at_different_headings(self):
  for ref in (0,60,140,-175):
   for sign in (-1,1):
    r=CalibratedMetaWristSwingRecognizer();events=[]
    for i in range(90):
     t=i/30;angle=ref+sign*min(max(t-1.6,0)*900,35);p=r.update(self.feature(angle,t))
     if p and p.phase=='completed':events.append(p.gesture)
    self.assertEqual(events,['swipe_left' if sign<0 else 'swipe_right'])
    self.assertAlmostEqual(r.reference_yaw_deg,ref)
 def test_moving_hand_does_not_calibrate(self):
  r=CalibratedMetaWristSwingRecognizer()
  for i in range(90):r.update(self.feature(i*2,i/30,wrist=i*3))
  self.assertIsNone(r.reference_yaw_deg)
 def test_natural_rest_offset_allows_both_outward_directions(self):
  for offset in (-23,23):
   for sign in (-1,1):
    r=CalibratedMetaWristSwingRecognizer();events=[]
    for i in range(135):
     t=i/30
     rest=offset*min(max(t-1.4,0)/1.2,1)
     swing=sign*min(max(t-3.2,0)*900,35)
     p=r.update(self.feature(77.5+rest+swing,t))
     if p and p.phase=='completed':events.append(p.gesture)
    self.assertEqual(events,['swipe_left' if sign<0 else 'swipe_right'])
 def test_fist_changes_do_not_recalibrate(self):
  r=CalibratedMetaWristSwingRecognizer()
  for i in range(45):r.update(self.feature(60,i/30))
  for i in range(45,65):r.update(self.feature(100,i/30,closed=True))
  self.assertAlmostEqual(r.reference_yaw_deg,60)
 def test_reset_requires_fresh_calibration(self):
  r=CalibratedMetaWristSwingRecognizer()
  for i in range(45):r.update(self.feature(60,i/30))
  r.reset();self.assertIsNone(r.reference_yaw_deg)
  for i in range(45):r.update(self.feature(-70,2+i/30))
  self.assertAlmostEqual(r.reference_yaw_deg,-70)
 def test_return_from_endpoint_is_not_opposite_swipe(self):
  r=CalibratedMetaWristSwingRecognizer();events=[]
  for i in range(120):
   t=i/30;delta=min(max(t-1.6,0)*500,50)-min(max(t-2.6,0)*100,50)
   p=r.update(self.feature(100+delta,t))
   if p and p.phase=='completed':events.append(p.gesture)
  self.assertEqual(events,['swipe_right'])
 def test_single_jump_not_swipe(self):
  r=CalibratedMetaWristSwingRecognizer();events=[]
  for i in range(90):
   t=i/30;p=r.update(self.feature(50 if t<1.6 else 135,t))
   if p and p.phase=='completed':events.append(p.gesture)
  self.assertEqual(events,[])

if __name__=='__main__':unittest.main()
