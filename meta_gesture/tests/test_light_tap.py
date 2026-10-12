import sys,unittest
from pathlib import Path
from meta_gesture.tests.test_meta_click import ClickTests
from meta_gesture.tests.test_calibrated_swipe import CalibrationTests
from meta_gesture.calibrated_meta_swipe import CalibratedMetaWristSwingRecognizer
class LightTapTests(unittest.TestCase):
    run_trace=ClickTests.run_trace
    feature=CalibrationTests.feature
    def test_single_closed_frame_with_observed_approach_and_release(self):
        self.assertEqual(len(self.run_trace([.6]*7+[.34,.24,.34,.6]+[.6]*8)),1)
    def test_lighter_sustained_contact(self):
        self.assertEqual(len(self.run_trace([.6]*7+[.21]*3+[.6]*8)),1)
    def test_missing_release_trajectory_still_rejects_single_frame(self):
        self.assertEqual(self.run_trace([.6]*7+[.34,.1,.6]+[.6]*8),[])
    def test_reclosing_oscillation_is_not_a_short_tap(self):
        self.assertEqual(self.run_trace([.6]*7+[.34,.1,.34,.15,.34,.6]+[.6]*8),[])
    def test_repeated_short_light_taps(self):
        self.assertEqual(len(self.run_trace([.6]*7+([.34,.24,.34]+[.6]*6)*5)),5)
    def test_natural_partial_reopen_completes_and_rearms(self):
        self.assertEqual(len(self.run_trace([.6]*7+([.1]*3+[.4]*7)*3)),3)
    def test_small_separation_inside_hysteresis_is_not_release(self):
        self.assertEqual(self.run_trace([.6]*7+[.1]*3+[.3]*22+[.6]*8),[])
    def test_stable_startup_calibrates_in_half_second(self):
        r=CalibratedMetaWristSwingRecognizer()
        for i in range(18):r.update(self.feature(20,i/30))
        self.assertIsNotNone(r.reference_yaw_deg)
if __name__=='__main__':unittest.main()
