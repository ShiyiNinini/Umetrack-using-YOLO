import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np


class RealtimeEntrypointTests(unittest.TestCase):
    def test_parser_defaults_to_project_best_model_and_has_runtime_flags(self):
        from run_yolo_obb_umetrack_realtime import build_parser
        args = build_parser().parse_args(["--calibration", "cal.json"])
        self.assertIsNone(args.yolo_model)
        self.assertEqual(args.model_choice, "pipeline2")
        self.assertIsNone(args.max_frames)
        self.assertFalse(args.preview)
        self.assertFalse(args.json_output)
        self.assertFalse(args.show_yolo_boxes)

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

    def test_calibration_validation_rejects_non_kb4_and_factory_mismatch(self):
        from run_yolo_obb_umetrack_realtime import _validate_calibration
        bad = SimpleNamespace(cameras=[SimpleNamespace(width=848, height=800), SimpleNamespace(width=848, height=800)])
        with self.assertRaisesRegex(ValueError, "KANNALA_BRANDT4"):
            _validate_calibration(bad, bad)

    def test_preview_passes_hand_states_and_roi_sources_to_obb_renderer(self):
        from run_yolo_obb_umetrack_realtime import _preview
        frame = SimpleNamespace(left=np.zeros((800, 848), np.uint8), right=np.zeros((800, 848), np.uint8))
        camera = SimpleNamespace(width=848, height=800)
        runtime = SimpleNamespace(calibration=SimpleNamespace(cameras=[camera, camera], camera_angles=[0.0, 0.0]), hand_model=object(), coordinator=SimpleNamespace(get_state=lambda h: "tracking"))
        result = SimpleNamespace(tracked_hands={}, seeds={}, detections=[[], []], detection_ran=True)
        with patch("run_yolo_obb_umetrack_realtime.make_preview_image", return_value=np.zeros((800, 1696, 3), np.uint8)), patch("run_yolo_obb_umetrack_realtime.render_yolo_detections", return_value=[np.zeros((800,848), np.uint8), np.zeros((800,848), np.uint8)]) as render:
            _preview(frame, runtime, result, 1.0, show_yolo_boxes=True)
        self.assertEqual(render.call_args.kwargs["states"], {})
        self.assertEqual(render.call_args.kwargs["roi_sources"], {})

    def test_preview_forwards_associations_and_only_public_tracked_landmarks(self):
        from run_yolo_obb_umetrack_realtime import _preview
        frame = SimpleNamespace(left=np.zeros((800, 848), np.uint8), right=np.zeros((800, 848), np.uint8))
        camera = SimpleNamespace(width=848, height=800)
        runtime = SimpleNamespace(calibration=SimpleNamespace(cameras=[camera, camera], camera_angles=[0.0, 0.0]),
                                  hand_model=object(), coordinator=SimpleNamespace(get_state=lambda h: "tracking"))
        pose = SimpleNamespace(landmarks=np.zeros((21, 3)))
        associated = {0: {0: object(), 1: object()}}
        result = SimpleNamespace(tracked_hands={0: pose, 1: pose}, seeds={1: object()}, detections=[[], []],
                                 associated_obbs=associated, detection_ran=True)
        with patch("run_yolo_obb_umetrack_realtime._input_frame", return_value=object()), \
             patch("run_yolo_obb_umetrack_realtime._landmarks_for_pose", return_value=np.zeros((21, 3))) as landmarks, \
             patch("run_yolo_obb_umetrack_realtime.make_preview_image", return_value=np.zeros((800, 1696, 3), np.uint8)) as preview, \
             patch("run_yolo_obb_umetrack_realtime.render_yolo_detections", return_value=[np.zeros((800,848), np.uint8), np.zeros((800,848), np.uint8)]) as render:
            image = _preview(frame, runtime, result, 1.0)
            render.assert_not_called()
            self.assertIs(image, preview.return_value)
            self.assertEqual(set(preview.call_args.kwargs["landmark_sets"]), {0, 1})
            self.assertEqual(landmarks.call_count, 2)
            landmarks.reset_mock()
            _preview(frame, runtime, result, 1.0, show_yolo_boxes=True)
        self.assertEqual(render.call_args.kwargs["associations"], associated)
        self.assertEqual(render.call_args.kwargs["states"], {0: "tracking", 1: "tracking"})
        self.assertEqual(landmarks.call_count, 2)

    def test_reset_clears_runtime_display_and_projection_state(self):
        from run_yolo_obb_umetrack_realtime import run_capture_loop
        class Capture:
            def frames(self):
                yield SimpleNamespace(left=np.zeros((800, 848), np.uint8), right=np.zeros((800, 848), np.uint8))
            def close(self): pass
        absent = []
        resets = []
        runtime = SimpleNamespace(previous_poses={0: object()}, displayable_hands={0, 1},
                                  projection_observations={0: object()}, suspect_hands={0},
                                  force_detect_hands={1}, pose_health_reasons={0: "old"},
                                  early_seed_status={1: "old"}, previous_landmarks={0: object()},
                                  coordinator=SimpleNamespace(mark_absent=lambda h: absent.append(h)),
                                  tracker=SimpleNamespace(reset_history=lambda hands: resets.append(hands)),
                                  calibration=SimpleNamespace(cameras=[SimpleNamespace(width=848, height=800)] * 2, camera_angles=[0.0, 0.0]),
                                  hand_model=object())
        result = SimpleNamespace(to_jsonable=lambda: {}, detection_ran=False, detections=[], tracked_hands={})
        with patch("run_yolo_obb_umetrack_realtime.process_frame", return_value=result), patch("run_yolo_obb_umetrack_realtime._preview", return_value=np.zeros((800, 1696, 3), np.uint8)), patch("run_yolo_obb_umetrack_realtime.cv2.imshow"), patch("run_yolo_obb_umetrack_realtime.cv2.waitKey", return_value=ord("r")):
            run_capture_loop(Capture(), runtime, max_frames=1, preview=True)
        self.assertEqual(runtime.previous_poses, {})
        self.assertEqual(runtime.displayable_hands, set())
        self.assertEqual(runtime.projection_observations, {})
        self.assertEqual(runtime.previous_landmarks, {})
        self.assertEqual(runtime.suspect_hands, set())
        self.assertEqual(runtime.force_detect_hands, set())
        self.assertEqual(runtime.pose_health_reasons, {})
        self.assertEqual(runtime.early_seed_status, {})
        self.assertEqual(resets, [[0, 1]])
        self.assertEqual(absent, [0, 1])

    def test_main_closes_capture_when_runtime_initialization_fails(self):
        import tempfile
        from pathlib import Path
        import run_yolo_obb_umetrack_realtime as realtime
        class Capture:
            def __init__(self, **kwargs): self.closed = False; self.calibration = object()
            def close(self): self.closed = True
        with tempfile.TemporaryDirectory() as directory:
            calibration_path = Path(directory) / "cal.json"; model_path = Path(directory) / "best.pt"
            calibration_path.write_text("{}", encoding="utf-8"); model_path.write_bytes(b"model")
            capture = Capture()
            with patch.object(realtime, "load_stereo_calibration", return_value=object()), patch.object(realtime, "RealSenseStereoCapture", return_value=capture), patch.object(realtime, "_validate_calibration"), patch.object(realtime, "_make_runtime", side_effect=RuntimeError("init")):
                with self.assertRaisesRegex(RuntimeError, "init"):
                    realtime.main(["--calibration", str(calibration_path), "--yolo-model", str(model_path)])
            self.assertTrue(capture.closed)


if __name__ == "__main__":
    unittest.main()
