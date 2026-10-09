# UmeTrack with YOLO OBB ROI

## Overview

This repository combines UmeTrack with an Intel RealSense T265 stereo input
and a YOLO oriented-bounding-box (OBB) hand detector. The public realtime
entrypoint, `run_yolo_obb_umetrack_realtime.py`, uses YOLO only for discovery,
verification, and recovery. It does not use MediaPipe or Palm. UmeTrack keeps
tracking continuously between detector runs, and each hand can be initialized,
tracked, or recovered independently; one or two hands are supported.

The T265 supplies native fisheye images at `848x800` in Y8 format. Calibration
is device-specific and must be exported from the T265 that will run the
pipeline; it is not included in this repository.

The optional realtime gesture interface is documented in
[Real-Time Gesture Interface V1 — Team Integration Guide](docs/realtime-gesture-interface.md). It provides per-hand
recognizer registration, temporal resets, static states and dynamic events.
Enable it with `--gestures`; concrete gesture algorithms are not yet registered.

## System Pipeline

The runtime preserves the native stereo frames and follows this flow:

```text
T265 native 848x800 Y8 stereo
  -> YOLO OBB in both views
  -> stereo geometry and hand-identity association
  -> per-hand/per-view PinholePlaneCameraModel crop cameras
  -> exactly one UmeTrack track call
  -> 21x3 world landmarks
  -> accepted-association preview and optional JSON diagnostics
```

An OBB is a detector observation, not a raw image crop. For a new or
recovering hand, associated detections in both views are converted into
geometry-aware `PinholePlaneCameraModel` crop cameras. Stable hands use their
previous UmeTrack pose to generate the next crop cameras.

## Recognition and Recovery Logic

### Detector scheduling

YOLO is scheduled per processed frame according to the public tracking state:

| Public tracking state | YOLO cadence |
| --- | --- |
| No displayed hands | Every processed frame |
| One displayed hand | `search_interval=10` |
| Two stable displayed hands | `verify_interval=30` |
| New tracking-only pose anomaly | One forced attempt on the next processed frame |

The last row is deliberately one-shot. A tracking-only anomaly discovered on a
frame where YOLO did not run queues one forced attempt for the next processed
frame. If YOLO already ran on the anomaly frame, that result is used and no
duplicate immediate attempt is scheduled. `tracker_output_missing` can still
queue the next attempt because there is no current pose to health-check. This
avoids a detector hot loop while preserving recovery progress.

### Pose-health checks

For a hand with previous and current tracked poses, the runtime marks the pose
unhealthy when any of these conditions holds:

- tracker output is missing;
- more than 50% of projected landmarks are outside either camera view; or
- the wrist moves more than 150 mm from the previous pose.

The boundaries are strict: exactly 50% outside and exactly 150 mm are healthy.
Newly seeded hands do not have a previous pose, so they use the projected-OBB
watchdog instead of this previous/current pose check.

### Strict early recovery

Recovery is per hand. The suspect stale wrist is excluded from bootstrap
identity context while a healthy sibling remains available to preserve its
temporal identity. An early candidate is accepted only when it has both exact
stereo views, valid stereo geometry and crop-camera inputs, finite pose/depth,
and a valid projected-OBB watchdog result. An accepted candidate restores only
that hand. A rejected candidate triggers recovery only for that hand.

If a candidate is unavailable, the hand remains hidden under internal grace
and the existing three-strike fallback; it does not create an immediate YOLO
hot loop. Hidden landmarks and OBBs are never displayed. Automated tests cover
these state transitions, but live crossing and recovery performance must be
measured on the target T265 and is not claimed from tests alone.

## Repository Layout

- `models/pipeline0.pt`, `models/pipeline1.pt`, `models/pipeline2.pt`, and `models/best_v4.pt` — switchable YOLO OBB weights; see the model-specific
  [README](models/README.md) and [AGPL license](models/LICENSE-AGPL-3.0.txt).
- `run_yolo_obb_umetrack_realtime.py` — native T265 realtime entrypoint.
- `run_yolo_obb_umetrack_replay.py` — deterministic synchronized-video replay.
- `lib/realtime/` — capture, calibration, OBB, geometry, crop, state, tracking
  orchestration, diagnostics, and overlay modules.
- `lib/tracker/` and `lib/models/` — UmeTrack tracking and model components.
- `tools/export_t265_calibration.py` — factory-calibration exporter.
- `tests/` — pipeline, replay, realtime, calibration, and overlay tests.

The repository also retains upstream evaluation and training-data utilities.
They are separate from the YOLO-only realtime entrypoint; legacy comparison
entrypoints are not the recommended discovery/recovery pipeline here.

## Requirements

- Python 3.9.12 in a Conda environment
- PyTorch and PyTorch3D
- NumPy, SciPy, OpenCV, and Ultralytics
- Intel `librealsense` Python bindings and an Intel RealSense T265

The exact PyTorch build depends on the host (CPU/CUDA/Apple Silicon). Use a
build compatible with your platform rather than assuming a CUDA-only wheel.
The T265 must expose both infrared fisheye views at native `848x800`.

## Installation

Create the environment first. Install PyTorch before PyTorch3D; select the
PyTorch command for the host from the [official PyTorch
selector](https://pytorch.org/get-started/locally/). This is the previously
verified CUDA 11.8 example, not a requirement for CPU or Apple Silicon:

```bash
conda create -n umetrack python=3.9.12
conda run -n umetrack python -m pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu118
```

Then install the remaining Python packages and PyTorch3D:

```bash
conda run -n umetrack python -m pip install av numpy scipy opencv-python ultralytics
conda run -n umetrack python -m pip install \
  "git+https://github.com/facebookresearch/pytorch3d.git@stable"
```

On Windows or Linux, first try the Python wheel:

```bash
conda run -n umetrack python -m pip install pyrealsense2
conda run -n umetrack python -c \
  "import pyrealsense2 as rs; print('T265 devices:', rs.context().query_devices().size())"
```

The smoke command should report at least one device with the T265 connected.
Import RealSense before OpenCV when diagnosing a local binding.

Before building on macOS, ensure Xcode Command Line Tools, CMake, Git, and a
working C/C++ toolchain are available. Install the command-line tools with
`xcode-select --install`. Homebrew is optional; if it is available, this is a
convenient way to install CMake and Git:

```bash
xcode-select --install
brew install cmake git
```

On macOS, especially with a T265, build the Python binding from librealsense
v2.53.1 when the wheel does not enumerate the device. The T265 is
discontinued, so current device and macOS compatibility varies:

```bash
git clone --branch v2.53.1 https://github.com/IntelRealSense/librealsense.git \
  /absolute/path/to/librealsense
conda run -n umetrack cmake -S /absolute/path/to/librealsense \
  -B /absolute/path/to/librealsense/build-py39 \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DBUILD_PYTHON_BINDINGS=ON \
  -DPYTHON_EXECUTABLE="$(conda run -n umetrack python -c 'import sys; print(sys.executable)')" \
  -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
  -DBUILD_TOOLS=OFF -DBUILD_WITH_OPENMP=OFF
conda run -n umetrack cmake --build /absolute/path/to/librealsense/build-py39 \
  --target pyrealsense2 pybackend2 -j 4
export PYTHONPATH=/absolute/path/to/librealsense/build-py39/wrappers/python:$PYTHONPATH
conda run -n umetrack python -c \
  "import pyrealsense2 as rs; print('T265 devices:', rs.context().query_devices().size())"
```

If CMake stops at the bundled pybind11 minimum-version policy, update the
`cmake_minimum_required` line in
`/absolute/path/to/librealsense/third-party/pybind11/CMakeLists.txt` to
`VERSION 3.5`, then rerun the configure and build commands. Confirm that the
T265 enumerates before starting tracking.

The runtime and replay code default to the bundled `models/pipeline2.pt`.
Use `--model-choice pipeline0`, `--model-choice pipeline1`, `--model-choice pipeline2`, or
`--model-choice best_v4` to switch between
the bundled models. You can also provide a custom path with `--yolo-model`
(realtime) or `--model` (replay); an explicit path takes precedence.

## Prepare T265 Calibration

Calibration is not bundled because factory intrinsics and extrinsics are
device-specific. Close RealSense Viewer and other camera clients, connect the
target T265, and export its native two-view calibration:

```bash
conda run -n umetrack python tools/export_t265_calibration.py \
  --output /absolute/path/to/t265_calibration.json
```

The exporter starts both infrared streams, records the factory
`KANNALA_BRANDT4` intrinsics/extrinsics at `848x800`, and captures no image
data. At startup, the realtime and replay paths compare the supplied
calibration with the active device where applicable; do not substitute generic
pinhole calibration.

## Run Realtime Tracking

Run commands from the repository root. The T265 and its calibration file must
be available first.

### Preview without JSON output

```bash
conda run --no-capture-output -n umetrack \
  python run_yolo_obb_umetrack_realtime.py \
    --calibration /absolute/path/to/t265_calibration.json \
    --yolo-model models/pipeline2.pt \
    --preview
```

### Preview with JSON diagnostics

```bash
conda run --no-capture-output -n umetrack \
  python run_yolo_obb_umetrack_realtime.py \
    --calibration /absolute/path/to/t265_calibration.json \
    --yolo-model models/pipeline2.pt \
    --preview --json-output \
    --verify-interval 30 --search-interval 10 \
  > /absolute/path/to/t265_tracking.jsonl
```

## Controls and Overlay Identity

With the preview open, the normal view keeps the YOLO detector boxes hidden so
the periodic 10/30-frame detector pass does not flash a box. Detection and
tracking continue unchanged. Add `--show-yolo-boxes` when a detector overlay is
needed for debugging:

```bash
python run_yolo_obb_umetrack_realtime.py \
  --calibration /absolute/path/to/t265_calibration.json \
  --yolo-model models/pipeline2.pt --preview --show-yolo-boxes
```

With the preview open:

- `S` saves the current preview frame.
- `R` resets hand tracking.
- `Q` or `Esc` exits.

Landmarks remain visible regardless of `--show-yolo-boxes`; the flag controls
only the detector boxes. Overlay ownership is stable: hand index `0` is `L/0`
in green, and hand index `1` is `R/1` in saturated pink. OBBs and landmarks are
drawn only for accepted stereo associations owned by that hand.
Raw, unassociated detections and hidden recovery candidates are not displayed.

## JSON Diagnostics

With `--json-output`, one JSON record is emitted per processed frame. Top-level
diagnostics include `forced_detection_hands` and
`early_seed_status`, whose per-hand values are `attempted`, `accepted`,
`rejected`, or `unavailable`. Each hand record reports `tracked`, `lifecycle`,
`anomaly_streak`, `suspect`, `pose_health_reason`, `decision`, `landmarks`,
and `raw`. `landmarks` contains the accepted UmeTrack 21x3 world landmarks;
`raw` contains per-view projected-landmark observations for a displayable
hand. Accepted detector associations are reported separately in top-level
`associated_obbs`; the watchdog outcome is `decision`, and pose health is
reported by `pose_health` and `pose_health_reason`. A hidden hand's landmarks
and accepted overlay data are omitted or null according to its state.

## Offline Replay

Replay synchronized native `848x800` left and right videos with a calibration
exported from a compatible T265:

```bash
conda run --no-capture-output -n umetrack \
  python run_yolo_obb_umetrack_replay.py \
    --left-video /absolute/path/to/left.mp4 \
    --right-video /absolute/path/to/right.mp4 \
    --calibration /absolute/path/to/t265_calibration.json \
    --model models/pipeline2.pt \
    --output /absolute/path/to/t265_replay.mp4 \
    --json-output /absolute/path/to/t265_replay.jsonl
```

Add `--max-frames N` for a bounded replay. The left and right videos must be
time-aligned stereo streams; replay writes a side-by-side video and JSONL
diagnostics. The replay video hides periodic YOLO boxes by default; add
`--show-yolo-boxes` to include them for detector diagnostics.

## Tests

Run the focused suites or the complete stdlib `unittest` suite:

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_replay.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_realtime.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_*.py'
```

The pre-release validation snapshot passed 265 tests (pipeline 92, replay 85,
realtime 10, plus the remaining repository suites). This is a release-time
snapshot, not a permanent guarantee for future changes or host environments.

## Known Limitations

- T265 calibration is device-specific and must be exported locally.
- The T265 is discontinued; macOS often requires a source-built
  `librealsense` Python binding.
- A duplicate AVFoundation warning can be benign, but a real traceback or
  failure to enumerate the camera is not.
- Two stereo views are required to bootstrap a hand.
- Automated tests do not prove successful hardware crossing or adaptive
  recovery acceptance; measure those behaviors on the target device.
- Detector quality depends on the capture domain, lighting, occlusion, and
  the supplied YOLO OBB weights.
- The bundled weights were supplied by the repository owner as a
  project-specific trained artifact. This release does not include the
  training dataset, training configuration, or training metrics; see the
  [model README](models/README.md). The repository owner is responsible for
  confirming rights to redistribute the weights and any associated data.

## Upstream UmeTrack Attribution

The underlying multi-view hand tracker is [facebookresearch/UmeTrack](https://github.com/facebookresearch/UmeTrack),
described in the paper [UmeTrack: Unified multi-view end-to-end hand tracking
for VR](https://research.facebook.com/publications/umetrack-unified-multi-view-end-to-end-hand-tracking-for-vr/).
The YOLO OBB/T265 adapter and recovery logic are integration code in this
repository. Upstream source and copyright notices remain in the tree.

## License

UmeTrack and this repository's integration code are distributed under the
[Creative Commons Attribution-NonCommercial 4.0 International license](LICENSE).
The bundled YOLO model has separate AGPL terms in
[`models/LICENSE-AGPL-3.0.txt`](models/LICENSE-AGPL-3.0.txt) and its
[model README](models/README.md). Before loading untrusted PyTorch model
files, review the official [PyTorch security guidance](https://github.com/pytorch/pytorch/blob/main/SECURITY.md#untrusted-models).

## Experimental first-person swipe recognition

`--swipe` enables a per-hand `WAIT_STABLE -> READY -> MOVING -> COOLDOWN`
recognizer and implies `--gestures`. Hand motion is the coordinate-wise median
of the displacements of UmeTrack landmarks 5, 20, 8, 17 and 11 in mm
(`motion_mode: "median5"`, from branch `shiyi_gesture_5`). On the same cued
T265 recordings it detected more swipes than the single-landmark baseline,
which remains available as `motion_mode: "palm20"` in the config. The
recognizer uses actual capture-clock time in live mode, time-aware smoothing,
displacement, speed, direction consistency, and vertical/depth excursion
limits. Tracking dropouts of up to `dropout_bridge_s` (0.3 s) are bridged;
longer tracking loss, long gaps and large position jumps reset history.
After cooldown the hand must stabilize before another action can trigger.
An opposite swipe within `return_suppression_s` (3 s) of a swipe is treated as
the hand returning and ignored, so a deliberate swipe back needs a short pause.

The head is assumed stationary. The provided config uses
`right_axis_camera: [-1, 0, 0]` and `up_axis_camera: [0, -1, 0]`, which matches
our front-facing T265 (the code defaults assume +X is the wearer's right). This
mapping is independent of hand identity or preview mirroring. Set
`right_axis_camera` and `up_axis_camera` in `configs/swipe_experimental.json`
to orthogonal unit vectors for the actual mounting. For a reversed horizontal
axis use `[-1, 0, 0]` as `right_axis_camera`. Mapping occurs once inside the
recognizer via `lib/gestures/coordinates.py`; the shared raw features are not
changed. There is no head-motion compensation.

From the repository root, keep your existing calibration and detector model:

```bash
conda run --no-capture-output -n umetrack \
  python -u run_yolo_obb_umetrack_realtime.py \
  --calibration /absolute/path/to/t265_calibration.json \
  --model-choice pipeline2 \
  --preview --json-output --swipe \
  --swipe-config configs/swipe_experimental.json \
  > swipe_live_new.jsonl 2> swipe_live_new.log
```

Use a fresh output name: shell `>` overwrites existing files. Completed events
appear in `gestures.events`; capture-clock time is `gestures.timestamp_s`.
The rule score is not a calibrated probability. The command does not record
video. Enabling `--gestures` alone retains the existing registry behavior;
swipe must be explicitly enabled. Thresholds were tuned on cued T265 swipe
sessions: about 70% of cued right-hand swipes were detected live. Left-hand
swipes are unreliable, because the detector often classifies an open left hand
as a right hand from the front, which makes its landmarks jitter.

### Swipe settings

All values live in `configs/swipe_experimental.json`. Swipe runs in its own
engine (`SwipeAwareEngine` in `lib/gestures/registry.py`), so the bridging and
return suppression below never affect thumbs, number or click gestures.

| Setting | Value | Purpose |
|---|---|---|
| `motion_mode` | `median5` | Five-landmark median motion (`palm20` = landmark 20 only) |
| `right_axis_camera` | `[-1, 0, 0]` | Front-facing camera: camera +X is the user's left |
| `start_speed_mm_s` | 110 | Speed that starts a swipe |
| `min_average_speed_mm_s` | 80 | Accept slower swipes |
| `min_displacement_mm` | 55 | Minimum sideways travel |
| `max_duration_s` | 1.2 | Slower swipes still count |
| `max_vertical_ratio`, `max_depth_ratio` | 1.0, 1.5 | Allow curved swipes |
| `max_gap_s` | 0.6 | YOLO frames on CPU can take about 0.3 s |
| `dropout_bridge_s` | 0.3 | Short tracking dropouts do not reset a swipe |
| `return_suppression_s` | 3.0 | Ignore the opposite swipe when the hand returns |

Setting `dropout_bridge_s` or `return_suppression_s` to 0 switches that fix off.

Offline replay of diagnostic JSONL uses the same recognizer and dropout
bridging, but not the return suppression of the live swipe engine:

```bash
conda run --no-capture-output -n umetrack \
  python tools/replay_swipe.py \
  --input /absolute/path/to/swipe_tracking_003.jsonl \
  --config configs/swipe_experimental.json \
  --assume-fps 15 \
  --output-dir /absolute/path/to/new_swipe_replay
```

Omit `--assume-fps` when records contain top-level `timestamp_s` or
`gestures.timestamp_s`. Missing timestamps require explicit estimated timing;
partially missing timestamps are rejected, and recorded timestamps cannot be
overridden. Frame-index gaps are retained in the estimated timeline. Never
attach timestamps from another recording. Here 15 FPS is only a reference
scenario, not a measured capture rate; compare 10/15/30 FPS to inspect
sensitivity. Real-time operation always uses the capture time, not this option.

Outputs are `frame_results.jsonl` (state and features for debugging),
`events.jsonl` (candidate completion events with source frame indices), and
`summary.json` (timing mode, input hash, config and limitations). Existing
output directories are refused. Estimated event times and durations must not
be reported as measured latency or ground truth. Unsignaled tracker identity
switches can still cause false events; a rule-based recognizer cannot repair
those identities. No recognition accuracy is available without independent
labels. Reset/validation and motion unit tests use synthetic trajectories.

### Switch palm-only versus five-point motion

The default `motion_mode` is `median5`, so `--swipe` enables the five-point
estimator. The landmark-20 baseline remains selectable for comparison as
`palm20`, either in `configs/swipe_experimental.json` or on the command line:

- Live: `--swipe --swipe-motion-mode palm20` or
  `--swipe --swipe-motion-mode median5`.
- Replay: `--motion-mode palm20` or `--motion-mode median5`.

`median5` uses IDs **5, 20, 8, 17, 11**. Each point is mapped to user axes and
smoothed with the same time-aware EMA. For velocity, take each point's displacement
from its corresponding point at the velocity-window start, then take the
coordinate-wise median. Candidate displacement similarly uses a fixed candidate
start frame. This is not a median of absolute point positions and not an
accumulation of frame-to-frame medians. All thresholds and state transitions are
shared. The step-jump check uses the selected motion estimate. Both modes record
five-point quality diagnostics, but these do not introduce additional rejection
conditions. The hand's own index-to-pinky axis never defines swipe left/right.

Run both modes on identical data and configuration with one command:

```bash
conda run --no-capture-output -n umetrack \
  python tools/compare_swipe_modes.py \
  --input /absolute/path/to/swipe_tracking_003.jsonl \
  --config configs/swipe_experimental.json \
  --assume-fps 15 \
  --output-dir /absolute/path/to/new_ab_comparison
```

As above, omit `--assume-fps` when measured timestamps exist. The output folder
must be new. Each mode has separate frame results, events, and a summary;
`comparison.json` records exact-frame differences and condition/state counts.
A shifted trigger may represent the same action, so exact-frame differences
are not counts of added/lost gestures. Condition counts are hand-frames, not
rejected action counts. More events alone do not establish improvement.

`frame_results.jsonl` includes `blocked_by` (unsatisfied conditions),
`window_quality` and, during candidates, `candidate_quality`. Quality records
contain the five displacements in the order above, median displacement,
median/max displacement residual in mm, and index-to-pinky axis angle change.
This angle is a partial orientation diagnostic, not full wrist rotation or head
motion. Tracking dropouts of up to `dropout_bridge_s` are skipped, not
interpolated; longer tracking loss resets the state through the existing
engine. Correlated model errors and unsignaled identity changes remain
limitations of both methods.
