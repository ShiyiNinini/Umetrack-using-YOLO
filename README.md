# UmeTrack with YOLO OBB ROI

This project tracks one or two hands in 3D from the two fisheye cameras on an Intel RealSense T265. YOLO oriented bounding boxes (OBBs) locate hands for initialisation, periodic verification and recovery. UmeTrack estimates the pose and maintains tracking between detector runs.

This is the stereo-camera research component of [Hand Gesture Recognition in AR](https://github.com/ShiyiNinini/Hand-Gesture-Recognition-in-AR). The Quest 3 demo in that repository uses Meta XR hand tracking and runs its gesture classifier on-device.

## How it works

```text
T265 stereo frames (848 × 800, Y8) + device calibration
  → YOLO OBB observations from both views when detection is scheduled
  → stereo association and geometry-aware crop cameras
  → UmeTrack pose estimation
  → 21 × 3 world-space landmarks per tracked hand
  → optional preview, JSON diagnostics and gesture interface
```

Each hand has its own tracking and recovery state, so one hand can be reacquired while the other keeps tracking. The default detector schedule searches every processed frame with zero tracked hands, every 10 frames with one, and verifies every 30 frames with two stable hands. See the [T265 guide](docs/t265-guide.md) for recovery rules and diagnostic fields.

## Try it

Clone this repository and follow the [environment setup](docs/t265-guide.md#installation). It uses Python 3.9, PyTorch, PyTorch3D, NumPy, SciPy, OpenCV, Ultralytics and the librealsense bindings for live capture. The guide includes a Conda setup and a macOS binding build.

### Live preview

Connect a T265 and export its factory calibration. Run these commands from the repository root with the environment active.

```sh
python tools/export_t265_calibration.py --output t265_calibration.json
python run_yolo_obb_umetrack_realtime.py \
  --calibration t265_calibration.json --model-choice pipeline2 --preview
```

Add `--show-yolo-boxes` to inspect accepted detector boxes, or `--json-output` for per-frame diagnostics. Press **R** to reset or **Q** to exit the preview.

### Offline replay

Use synchronized native-resolution left and right videos with their capture calibration.

```sh
python run_yolo_obb_umetrack_replay.py \
  --left-video left.mp4 --right-video right.mp4 \
  --calibration t265_calibration.json --model-choice pipeline2 \
  --output replay.mp4 --json-output replay.jsonl
```

## Explore the code

| Path | Contents |
| --- | --- |
| [Live entry point](run_yolo_obb_umetrack_realtime.py) | T265 capture, preview and optional diagnostics. |
| [Replay entry point](run_yolo_obb_umetrack_replay.py) | Process synchronized stereo video pairs offline. |
| [Realtime library](lib/realtime) | Calibration, association, crop cameras, tracking state and diagnostics. |
| [Model files](models/README.md) | Detector weights, checksums, selection and provenance. |
| [Gesture interface](docs/realtime-gesture-interface.md) | Optional registration API for per-hand recognizers. |
| [Tests](tests) | Calibration, detector scheduling, recovery, replay and gesture interface checks. |

```sh
python -m unittest discover -s tests -p 'test_*.py'
```

Live use requires device-specific calibration. Two stereo views are needed to initialise a hand. Test results cover software behaviour on the supplied cases. Live tracking quality depends on the hardware, capture conditions and selected detector.

## Credits and terms

The pose estimator builds on [Meta Research's UmeTrack](https://github.com/facebookresearch/UmeTrack). See the root [CC BY-NC 4.0 license](LICENSE) for the UmeTrack tree and the [model documentation](models/README.md) for the separately distributed YOLO weights and AGPL terms.
