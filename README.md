# UmeTrack: Unified multi-view end-to-end hand tracking for VR

## Introduction
This is the project page for the paper [UmeTrack: Unified multi-view end-to-end hand tracking for VR](https://research.facebook.com/publications/umetrack-unified-multi-view-end-to-end-hand-tracking-for-vr/). The *pre-trained inference model*, **sample code for running the inference model** and **the dataset** are all included in this project.

## Environment setup
```bash
conda create --name umetrack python=3.9.12
conda activate umetrack
pip install av numpy scipy opencv-python "git+https://github.com/facebookresearch/pytorch3d.git@stable" 
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## UmeTrack_data
The data is stored in the submodule *UmeTrack_data*.
* `raw_data` contains the raw images from the 4 fisheye sensors placed on a headset. Each recording consists of a mp4 file and a json file.
* `torch_data` is used when we train the models. The data are generated from `raw_data` but are packed to be more friendly for batching during training.
  * `mono.torch.bin` contains the image data that have been resampled using pinhole cameras.
  * `labels.torch.bin` contains the hand pose labels
  * `mono.torch.idx` and `labels.torch.idx` are indices into the above 2 files to allow random access to the data without reading data into memory.

## Running the code
Run evaluations using **known** skeletons on `raw_data`
```
python run_eval_known_skeleton.py
```

Run evaluations using **unknown** skeletons on `raw_data`
```
python run_eval_unknown_skeleton.py
```

Gather evaluation results for `raw_data`
```
python load_eval.py
```

Run evaluations using on `torch_data`
```
python run_inference_torch_data.py
```

## Realtime RealSense preview

The realtime stereo adapter is in `run_realtime_stereo.py`. It imports the
RealSense Python module as `pyrealsense2`.

On Windows, the PyPI wheel is usually enough:

```bash
# Windows
pip install pyrealsense2
```

On macOS, especially with the Intel RealSense T265, `pyrealsense2-macosx` may
install successfully but still enumerate zero devices. The recommended macOS
path is to build librealsense locally with Python bindings.

We have verified `librealsense` `v2.53.1` with Intel RealSense T265. Clone that
version first:

```bash
git clone --branch v2.53.1 https://github.com/IntelRealSense/librealsense.git ~/librealsense
```

Build the Python 3.9 bindings for the `umetrack` conda environment:

```bash
conda activate umetrack

cmake -S ~/librealsense \
  -B ~/librealsense/build-py39 \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DBUILD_PYTHON_BINDINGS=ON \
  -DPYTHON_EXECUTABLE="$(which python)" \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_GRAPHICAL_EXAMPLES=OFF \
  -DBUILD_TOOLS=OFF \
  -DBUILD_WITH_OPENMP=OFF

cmake --build ~/librealsense/build-py39 --target pyrealsense2 pybackend2 -j 4
```

If CMake stops at the bundled `pybind11` minimum-version policy, update
`~/librealsense/third-party/pybind11/CMakeLists.txt` so its
`cmake_minimum_required` line uses `VERSION 3.5`, then run the two CMake
commands again.

Confirm the Python binding files exist:

```bash
ls ~/librealsense/build-py39/wrappers/python
```

You should see files similar to:

```text
pyrealsense2.cpython-39-darwin.so
pybackend2.cpython-39-darwin.so
```

The script automatically tries these local binding paths:

```text
~/librealsense/build-py39/wrappers/python
~/librealsense/build/wrappers/python
```

You can also set an explicit path if your build directory is different:

```bash
export REALSENSE_PYTHON_PATH=/path/to/librealsense/build-py39/wrappers/python
```

Check that Python can import the locally built binding:

```bash
PYTHONPATH=~/librealsense/build-py39/wrappers/python \
python -c "import pyrealsense2 as rs; print(rs.__version__)"
```

For Intel RealSense T265, the adapter reads the two fisheye streams at
`848x800@30` and shows them side by side:

```bash
python run_realtime_stereo.py \
  --source realsense \
  --realsense-stream infrared \
  --preview-only
```

Press `q` or `Esc` to close the preview window.

### Export calibration and replay recorded T265 stereo videos

Export the complete factory calibration while a T265 is connected. The
exporter always uses the native fisheye image size (`848x800`) and writes a
two-camera JSON file compatible with the offline replay loader. Existing files
are protected; pass `--force` only when replacing one intentionally:

```bash
conda run -n umetrack python tools/export_t265_calibration.py \
  --output /absolute/path/calibration.json
```

Replay synchronized stereo videos (both must be native `848x800` streams) with
the YOLO-OBB model and the exported calibration:

```bash
conda run -n umetrack python run_yolo_obb_umetrack_replay.py \
  --left-video /absolute/path/left.mp4 \
  --right-video /absolute/path/right.mp4 \
  --calibration /absolute/path/calibration.json \
  --model /Users/nishiyi/Documents/FYP/best.pt \
  --output /absolute/path/replay.mp4 \
  --json-output /absolute/path/replay.jsonl
```

For a bounded smoke test, add `--max-frames N` (for example,
`--max-frames 30`) to stop after N successfully read stereo frames. Without
this option replay processes the complete synchronized input stream.

The replay output is an annotated side-by-side video plus per-frame JSONL
diagnostics. The calibration exporter does not capture or save image frames.

### Realtime UmeTrack landmarks

The realtime adapter reads T265 factory intrinsics and left-to-right
extrinsics directly from the active fisheye stream profiles. The T265
`KANNALA_BRANDT4` projection is preserved rather than treating its four
coefficients as UmeTrack `FishEye62` coefficients.

The production bootstrap uses only MediaPipe's standalone palm detector. On
the verified macOS arm64/Python 3.9 setup, install LiteRT 1.3.0:

```bash
conda run -n umetrack python -m pip install "ai-edge-litert==1.3.0"
conda run -n umetrack python ../mediapipe_hand_landmarker/download_model.py
conda run -n umetrack python tools/extract_palm_detector.py \
  ../mediapipe_hand_landmarker/models/hand_landmarker.task
```

LiteRT 1.4.0 is intentionally not used on this setup: its macOS arm64 wheel
links `libpywrap_litert_common.dylib` but does not contain that library. The
1.3.0 interpreter is statically linked and has been verified with the extracted
model. No model is downloaded or extracted implicitly at runtime.

Run automatic one- or two-hand initialization and realtime UmeTrack inference:

```bash
MPLCONFIGDIR=/tmp/umetrack-mpl \
XDG_CACHE_HOME=/tmp/umetrack-cache \
conda run -n umetrack python run_realtime_stereo.py \
  --source realsense \
  --realsense-stream infrared \
  --bootstrap palm \
  --palm-model ../mediapipe_hand_landmarker/models/hand_detector.tflite \
  --hand auto \
  --preview
```

Add `--json-output` to write one JSON record per processed frame. Each tracked
hand contains UmeTrack joint angles, wrist transform, view count, and 21 3D
landmarks in millimetres. The palm detector is used only to create/verify the
ROI; the displayed and exported landmarks come from UmeTrack. Per-hand JSON
also reports `tracking_state`, `roi_source`, `palm_score`, `matched_views`,
`palm_reprojection_error_px`, and `single_view_age`.

With `--hand auto`, the adapter can initialize and track both hands. The
preview renders hand index 0 as a green `L/0` skeleton and hand index 1 as a
magenta `R/1` skeleton. A `hands=2` counter alone is not proof of successful
dual-hand tracking: both differently coloured skeletons must be visibly
attached to two physical hands. The status line reports raw left/right
detection counts as `det=L/R`, two-track wrist separation as `sep=...mm`, and
the most recent accepted bootstrap reprojection error as `err=...`.

Both fisheye cameras must see each hand for stereo bootstrap. Keep cables and
mounts out of both circular images and place the hands roughly 100–1000 mm from
the camera. The overlay reports `DETECTING` until stereo initialization
succeeds, then switches to `TRACKING`.

`--bootstrap mediapipe --mediapipe-model ...` and `--bootstrap manual` remain
available as comparison and smoke-test paths. Palm is the default. In
`--hand auto` mode initial acquisition requires two stereo palm pairs; use
`--hand left` or `--hand right` for an intentional single-hand startup.

On macOS, camera and MediaPipe Metal access may be unavailable from sandboxed
shells even when USB enumeration works. Run the command from Terminal if a
sandbox reports zero devices or cannot create a Metal graphics service.

### YOLO OBB realtime T265 mode

The isolated `run_yolo_obb_umetrack_realtime.py` entrypoint uses native 848x800
T265 fisheye frames, a required stereo calibration JSON, and the project OBB
model. It performs YOLO-only discovery/recovery (MediaPipe is not used) and
keeps UmeTrack temporal poses between detector frames. Hand index `0` (`L/0`)
is always rendered in green; hand index `1` (`R/1`) is always rendered in
pink/magenta. The preview draws OBBs only for an accepted stereo association
(the same hand matched in both views). A pose that is temporarily unmatched is
kept only as an internal anomaly-grace candidate and is not displayed.

Detection cadence is state-dependent: when only one hand is tracked, or a hand
is recovering, discovery/recovery uses `--search-interval` (default `10`);
when both hands are stable, verification uses `--verify-interval` (default
`30`, the stable two-hand default). Both options can be overridden on the
command line.

For continuously tracked hands with previous/current pose context, pose
health is checked on processed frames. Newly seeded hands are instead
validated by the stereo projected-OBB watchdog. If tracker output is missing,
more than 50% of projected landmarks fall outside either view, or the wrist
jumps by more than 150 mm, that hand is anomalous. A new
anomaly found on a tracking-only frame queues exactly one YOLO attempt on the
next processed frame. If YOLO already ran on the anomaly frame, its accepted
verification/candidate resolves it; otherwise the suspect remains hidden and
continues normal search and the existing three-strike fallback, without a
duplicate immediate force or hot loop. `tracker_output_missing` may still
queue the next attempt because there is no current pose to verify. A strict
valid two-view candidate may restore only that hand early, and a healthy
sibling hand is not reset. This remains YOLO-only (no MediaPipe/Palm), with
the existing default intervals, models, and confidence unchanged.

The JSON must describe two `KANNALA_BRANDT4` cameras at native `848x800`.
Startup compares every intrinsic/distortion/extrinsic value against the active
T265 factory calibration and refuses mismatched or generic pinhole calibration.

```bash
conda run -n umetrack python run_yolo_obb_umetrack_realtime.py \
  --calibration /Users/nishiyi/Documents/FYP/T265-dataset/t265_calibration.json \
  --yolo-model /Users/nishiyi/Documents/FYP/best_v4.pt \
  --preview --json-output --verify-interval 30 --search-interval 10 \
  --max-frames 600 > /private/tmp/t265_adaptive_crossing.jsonl
```

Preview controls are `S` (save a frame), `R` (reset hand tracking), and
`Q`/`Esc` (quit). Without `--preview`, JSON records are printed only when
`--json-output` is supplied. The command above is bounded to 600 frames and
uses the current CLI options and absolute calibration/model paths. Hardware
latency or recovery success must be confirmed from the JSON, including
`forced_detection_hands`, `early_seed_status`, and each hand's lifecycle,
anomaly streak, and pose-health fields; this example does not claim those
results in advance.



## Results
Ours results are compared to [[Han et al. 2020]](https://research.facebook.com/publications/megatrack-monochrome-egocentric-articulated-hand-tracking-for-virtual-reality/). There are some minor differentces between the metrics here and Table 3 in the main paper.
* The formula we used internally was slightly different from **MPJPA** metric and we made a mistake in putting those numbers in the main paper. The table below is updated using **eq. 10** introduced the main paper.
* The skeleton calibration has been improved compared to when we published the paper. As a result, we are showing superior results in the **Unknown hand skeleton** category.

<table class="center">
<thead>
  <tr>
    <th class="tg-0lax">Method</th>
    <th class="tg-0lax" colspan="4"> Known hand skeleton</th>
    <th class="tg-0lax" colspan="4">Unknown hand skeleton</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td class="tg-0lax"></td>
    <th class="tg-0lax" colspan="2">separate-hand</th>
    <th class="tg-0lax" colspan="2">hand-hand</th>
    <th class="tg-0lax" colspan="2">separate-hand</th>
    <th class="tg-0lax" colspan="2">hand-hand</th>
  </tr>
  <tr>
    <td class="tg-0lax"></td>
    <td class="tg-0lax">MPJPE</td>
    <td class="tg-0lax">MPJPA</td>
    <td class="tg-0lax">MPJPE</td>
    <td class="tg-0lax">MPJPA</td>
    <td class="tg-0lax">MPJPE</td>
    <td class="tg-0lax">MPJPA</td>
    <td class="tg-0lax">MPJPE</td>
    <td class="tg-0lax">MPJPA</td>
  </tr>
  <tr>
    <td class="tg-0lax">[Han et al. 2020]</td>
    <td class="tg-0lax">9.9</td>
    <td class="tg-0lax">4.63</td>
    <td class="tg-0lax">10.8</td>
    <td class="tg-0lax">4.09</td>
    <td class="tg-0lax">12.9</td>
    <td class="tg-0lax">4.67</td>
    <td class="tg-0lax">13.6</td>
    <td class="tg-0lax">4.17</td>
  </tr>
  <tr>
    <td class="tg-0lax">Ours</td>
    <td class="tg-0lax">9.4</td>
    <td class="tg-0lax">3.92</td>
    <td class="tg-0lax">10.6</td>
    <td class="tg-0lax">3.47</td>
    <td class="tg-0lax">10.0</td>
    <td class="tg-0lax">3.86</td>
    <td class="tg-0lax">10.9</td>
    <td class="tg-0lax">3.44</td>
  </tr>
</tbody>
</table>

## Reference
```
@inproceedings{han2022umetrack,
  title = {UmeTrack: Unified multi-view end-to-end hand tracking for {VR}},
  author = {Shangchen Han and Po{-}Chen Wu and Yubo Zhang and Beibei Liu and Linguang Zhang and Zheng Wang and Weiguang Si and Peizhao Zhang and Yujun Cai and Tomas Hodan and Randi Cabezas and Luan Tran and Muzaffer Akbay and Tsz{-}Ho Yu and Cem Keskin and Robert Wang},
  booktitle = {{SIGGRAPH} Asia 2022 Conference Papers, {SA} 2022, Daegu, Republic of Korea, December 6-9, 2022},
  year = {2022}
}
```

## License
UmeTrack is licensed under the Creative Commons Attribution-NonCommerial 4.0 International License, as found in the LICENSE file.
