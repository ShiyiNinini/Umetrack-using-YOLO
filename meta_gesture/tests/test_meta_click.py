import sys,unittest
from pathlib import Path
from meta_gesture import server as quest_live_server
from meta_gesture.meta_single_click import MetaSingleClickRecognizer
from meta_gesture.core.schema import HandSample
from meta_gesture.core.features import extract_features
from meta_gesture.tests.fixtures import synthetic_hand
import numpy as np

class ClickTests(unittest.TestCase):
 def run_trace(self,distances,speed=0):
  rec=MetaSingleClickRecognizer();prev=None;events=[]
  for i,d in enumerate(distances):
   p=synthetic_hand();p[0]=p[1]+[60*d,0,0];p+=np.array([speed*i/30,0,500])
   f=extract_features(HandSample(1,'right',1,True,p),i/30,prev);prev=f
   r=rec.update(f)
   if r and r.phase=='completed':events.append(r)
  return events
 def test_deliberate_click_once(self):self.assertEqual(len(self.run_trace([.6]*7+[.1]*5+[.6]*20)),1)
 def test_short_deliberate_click(self):self.assertEqual(len(self.run_trace([.6]*7+[.1]*3+[.6]*8)),1)
 def test_unconfirmed_open_blip_allows_retry(self):self.assertEqual(len(self.run_trace([.6]*7+[.1,.6]+[.1]*4+[.6]*8)),1)
 def test_single_frame_contact_rejected(self):self.assertEqual(self.run_trace([.6]*7+[.1]+[.3]*5+[.6]*8),[])
 def test_shallow_contact_rejected(self):self.assertEqual(self.run_trace([.6]*7+[.23]*8+[.6]*8),[])
 def test_unstable_contact_rejected(self):self.assertEqual(self.run_trace([.6]*7+[.1,.3]*4+[.6]*8),[])
 def test_fast_motion_rejected(self):self.assertEqual(self.run_trace([.6]*7+[.1]*5+[.6]*8,350),[])
 def test_long_hold_rejected(self):self.assertEqual(self.run_trace([.6]*7+[.1]*23+[.6]*8),[])
 def test_already_pinched_rejected(self):self.assertEqual(self.run_trace([.1]*5+[.6]*8),[])
 def test_clear_rearm_allows_second(self):self.assertEqual(len(self.run_trace([.6]*7+[.1]*5+[.6]*15+[.1]*5+[.6]*8)),2)

if __name__=='__main__':unittest.main()
