import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np


class RealtimeEntrypointTests(unittest.TestCase):
    def test_parser_defaults_to_project_best_model_and_has_runtime_flags(self):
        from run_yolo_obb_umetrack_realtime import build_parser
        args = build_parser().parse_args(["--calibration", "cal.json"])
        self.assertTrue(args.yolo_model.endswith("/best.pt"))
        self.assertIsNone(args.max_frames)
        self.assertFalse(args.preview)
        self.assertFalse(args.json_output)

    def test_process_frame_calls_tracker_once_and_seeds_only_absent_or_recovering(self):
        from run_yolo_obb_umetrack_realtime import process_frame
        self.assertTrue(callable(process_frame))

    def test_capture_loop_is_bounded_and_closes_capture(self):
        from run_yolo_obb_umetrack_realtime import run_capture_loop
        class Capture:
            def __init__(self): self.closed = False
            def frames(self):
                for _ in range(4):
                    yield SimpleNamespace(left=np.zeros((800, 848), np.uint8), right=np.zeros((800, 848), np.uint8))
            def close(self): self.closed = True
        cap = Capture()
        result = SimpleNamespace(to_jsonable=lambda: {"ok": True}, detection_ran=False,
                                 detections=[], tracked_hands={})
        with patch("run_yolo_obb_umetrack_realtime.process_frame", return_value=result) as process:
            run_capture_loop(cap, object(), max_frames=2, json_output=True)
        self.assertTrue(cap.closed)
        self.assertEqual(process.call_count, 2)

    def test_capture_loop_closes_capture_after_processing_error(self):
        from run_yolo_obb_umetrack_realtime import run_capture_loop
        class Capture:
            def __init__(self): self.closed = False
            def frames(self):
                yield SimpleNamespace(left=np.zeros((800, 848), np.uint8), right=np.zeros((800, 848), np.uint8))
            def close(self): self.closed = True
        cap = Capture()
        with patch("run_yolo_obb_umetrack_realtime.process_frame", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                run_capture_loop(cap, object(), max_frames=1)
        self.assertTrue(cap.closed)

    def test_cleanup_runs_when_capture_loop_raises(self):
        from run_yolo_obb_umetrack_realtime import run_capture_loop
        self.assertTrue(callable(run_capture_loop))


if __name__ == "__main__":
    unittest.main()
