import sys,unittest,numpy as np
from pathlib import Path
from meta_gesture import server as quest_live_server
from meta_gesture.meta_thumbs import MetaThumbsRecognizer
from meta_gesture.core.schema import HandSample
from meta_gesture.core.features import extract_features
from meta_gesture.tests.fixtures import thumb_points

class ThumbTests(unittest.TestCase):
 def feature(self,q,t,opened=False):
  p=thumb_points(up=False,opened=opened)
  # Rotate the whole hand; preserve shape while setting thumb +Y cosine.
  angle=np.arccos(q);c=np.cos(angle);s=np.sin(angle)
  p=p@np.array([[c,-s,0],[s,c,0],[0,0,1]]).T
  return extract_features(HandSample(1,'right',1,True,p),t,coordinate_frame='quest_tracking')
 def hold(self,r,q):
  result=None
  for i in range(8):result=r.update(self.feature(q,i/30))
  return result
 def test_tilted_up_entry(self):
  p=self.hold(MetaThumbsRecognizer(),.67);self.assertEqual((p.gesture,p.phase),('thumbs_up','active'))
 def test_entry_retention_hysteresis(self):
  r=MetaThumbsRecognizer();self.assertIsNone(self.hold(r,.55));self.hold(r,.67)
  self.assertEqual(r.update(self.feature(.55,.3)).gesture,'thumbs_up')
  self.assertIsNone(r.update(self.feature(.45,.4)))
 def test_open_hand_not_thumb(self):
  r=MetaThumbsRecognizer()
  for i in range(8):self.assertIsNone(r.update(self.feature(.9,i/30,True)))
 def test_down_unchanged(self):self.assertEqual(self.hold(MetaThumbsRecognizer(),-.65).gesture,'thumbs_down')
 def test_reset_clears_retention(self):
  r=MetaThumbsRecognizer();self.hold(r,.67);r.reset();self.assertIsNone(r.update(self.feature(.55,.5)))

if __name__=='__main__':unittest.main()
