# Real-Time Gesture Interface V1 — Team Integration Guide

This guide explains how to connect a gesture recognizer to the existing T265 → YOLO-OBB → UmeTrack pipeline. Every team member uses the same input types, shared features and output contract.

**Current status:** the interface, tracking adapter, feature extraction, registration mechanism and realtime hook are implemented. The registry is initially empty. Swipe, click, thumbs and number recognition algorithms are still to be implemented. An empty result does not demonstrate recognition failure until recognizers have been registered. Interface tests do not establish recognition accuracy or hardware latency.

## 1. What each team member needs to do

1. Agree on the exact physical definition of your gesture (Section 10).
2. Create a recognizer file under `lib/gestures/recognizers/`, using the existing template.
3. Implement `update(features)` and `reset()`.
4. Return a `GestureProposal` using one of the supported names and phases.
5. Test the recognizer without a camera using `TrackingFrame` samples.
6. Register a factory in `lib/gestures/registry.py`.
7. Run the existing realtime entrypoint with `--gestures`.
8. Check results through JSON output or a Python callback, then evaluate on shared T265 recordings.

A recognizer does not need to open a camera, load YOLO or UmeTrack, parse diagnostic JSON, draw a preview, or execute AR commands. The core gesture package uses NumPy and the Python standard library; running the full camera pipeline still requires the existing project dependencies.

## 2. Architecture and ownership

```text
T265 stereo frames
    ↓
Existing YOLO-OBB / UmeTrack tracking
    ↓ accepted per-hand landmarks and tracking health
TrackingAdapter.from_result(...)
    ↓ TrackingFrame containing HandSample objects
GestureEngine.update(frame)                       one call per captured frame
    ├─ shared feature extraction
    ├─ independent recognizer instances for each hand
    ├─ reset handling and completion-edge filtering
    └─ conflict handling
    ↓ GestureResult
    ├─ states: currently active static poses
    └─ events: newly completed dynamic actions
    ↓
Application callback / JSON consumer / future AR interaction layer
```

| File | Responsibility | Typical owner |
| --- | --- | --- |
| `lib/gestures/schema.py` | Public data types and supported gesture names | Integration owner |
| `lib/gestures/tracking_adapter.py` | Convert accepted tracking diagnostics into gesture input | Integration owner |
| `lib/gestures/features.py` | Shared coordinate normalization and motion features | Integration owner |
| `lib/gestures/engine.py` | Dispatch, per-hand lifecycle and result assembly | Integration owner |
| `lib/gestures/registry.py` | Register recognizer factories | Integration owner, with team contributions |
| `lib/gestures/recognizers/template.py` | Minimal recognizer template | Copy for each implementation |
| `lib/gestures/recognizers/<your_gesture>.py` | Gesture-specific rules, temporal state and parameters | Gesture owner |
| `tests/test_gesture_interface.py` | Interface and realtime-hook contract tests | Integration owner |
| `run_yolo_obb_umetrack_realtime.py` | Existing camera loop with optional gesture hook | Tracking/integration owner |

Keep shared feature formulas in `features.py`. If multiple gestures need finger curl, agree on one formula and add it there rather than independently implementing different meanings of “curl”. V1 does not yet provide finger-angle or curl features.

## 3. Run the interface

### 3.1 Real camera entrypoint

Run from the repository root, using the existing `umetrack` environment. Connect the T265 and replace the calibration placeholder with the file exported from that device. See the [project README](../README.md) for installation and calibration setup.

```bash
conda run --no-capture-output -n umetrack \
  python run_yolo_obb_umetrack_realtime.py \
  --calibration /absolute/path/to/t265_calibration.json \
  --model-choice pipeline2 \
  --preview \
  --gestures \
  --json-output
```

| Option | Effect |
| --- | --- |
| `--gestures` | Build the engine from the registry and run it after tracking on each frame |
| `--json-output` | Print frame diagnostics; when gestures are enabled, include a nested `gestures` object |
| `--preview` | Show the existing tracking preview; this interface does not add gesture labels to the image |
| `--max-frames 300` | Optional bounded run for integration checks |

With an empty registry, the nested result contains `states: []` and `events: []`. Without `--gestures`, the CLI does not create a gesture engine. `--gestures` alone runs the engine but does not display its results; use JSON output or the callback described below.

When the preview has focus, lowercase `r` resets tracking and gesture state. Lowercase `q` or Escape exits. The loop also resets a supplied engine when it starts, so do not expect preloaded recognition history to survive entry into `run_capture_loop`.

### 3.2 Camera-free smoke example

This complete example verifies that imports, input construction and serialization work. Run it in Python from the repository root. The coordinates are synthetic and are not a gesture dataset.

```python
import json
import numpy as np
from lib.gestures import GestureEngine, HandSample, TrackingFrame

engine = GestureEngine()
points = np.zeros((21, 3), dtype=float)
points[:, 2] = 500.0
points[8, 0] = 30.0
points[17, 0] = -30.0  # Nonzero palm width is required.

frame = TrackingFrame(
    frame_id=0,
    timestamp_s=1.0,
    hands=(HandSample(
        hand_id=0,
        handedness="left",
        segment_id=0,
        valid=True,
        landmarks_world_mm=points,
    ),),
)
result = engine.update(frame)
assert result.states == () and result.events == ()
print(json.dumps(result.to_jsonable(), indent=2))
```

Expected output:

```json
{
  "schema_version": "gesture_result_v1",
  "frame_id": 0,
  "timestamp_s": 1.0,
  "states": [],
  "events": []
}
```

`GestureEngine()` is deliberately empty. It does not automatically read the registry. Use `build_gesture_engine()` from `lib.gestures.registry` to load registered factories, or pass factories explicitly to the constructor.

## 4. Understand the input

There are two input levels. The integration layer supplies `TrackingFrame` to the engine. Individual gesture recognizers receive `HandFeatures`, which the engine calculates for one valid hand at a time.

### 4.1 `TrackingFrame`: one complete frame

| Field | Type / default | Contract |
| --- | --- | --- |
| `frame_id` | Nonnegative integer | Strictly increases between engine updates; need not be consecutive |
| `timestamp_s` | Finite float, seconds | Strictly increases and uses the same clock throughout the stream |
| `hands` | Tuple of `HandSample` | Full set of hands for this frame; no duplicate IDs |
| `coordinate_frame` | String, `"left_camera"` | Must remain unchanged until engine reset |
| `landmark_layout` | `"umetrack_21"` | The only supported ordering |

Call the engine for every frame, including frames with no valid hands. For a custom source, `hands=()` reports that no hands are present. Omitting one previously present hand resets that hand.

The realtime hook sets `timestamp_s = (left_time + right_time) / 2`. The current live capture implementation uses host monotonic time in seconds. This is not a Unix date/time and is not claimed to be a device hardware timestamp. Never substitute processing FPS for capture time when calculating motion.

### 4.2 `HandSample`: one hand before feature extraction

| Field | Type | Contract |
| --- | --- | --- |
| `hand_id` | Nonnegative integer | Stable tracking slot; current adapter uses 0 and 1 |
| `handedness` | `"left"`, `"right"` or `None` | Current adapter maps slot 0 to left and slot 1 to right |
| `segment_id` | Nonnegative integer | Identifies a continuous tracking segment |
| `valid` | Boolean | Whether the sample is usable for recognition |
| `landmarks_world_mm` | `(21, 3)` array or `None` | Finite XYZ coordinates in millimetres; required when valid |

To report an unusable sample explicitly, use `valid=False, landmarks_world_mm=None`. Do not fill the array with zeros to stand in for missing tracking.

The realtime adapter reads `result.diagnostics["hands"][str(hand_id)]` directly. It accepts a hand only when `tracked` is true, `lifecycle` is `"tracking"`, `suspect` is false, and the landmark array is finite with shape `(21, 3)`. Missing health fields are not treated as proof of valid tracking. Malformed arrays are converted to invalid samples by the adapter; constructing a malformed `HandSample` directly raises an error instead.

The adapter increments a hand's segment on a valid-to-invalid transition. A custom source must also change `segment_id` if identity is reset without an intervening missing frame. A long timestamp gap resets the engine's history even if the externally supplied segment ID stays unchanged.

### 4.3 UmeTrack landmark ordering

**Do not copy MediaPipe indices into these recognizers.** UmeTrack's wrist is index 5; its thumb and index fingertips are indices 0 and 1.

| Index | Landmark |
| --- | --- |
| 0 | Thumb fingertip |
| 1 | Index fingertip |
| 2 | Middle fingertip |
| 3 | Ring fingertip |
| 4 | Pinky fingertip |
| 5 | Wrist joint |
| 6–7 | Thumb intermediate and distal frames |
| 8–10 | Index proximal, intermediate and distal frames |
| 11–13 | Middle proximal, intermediate and distal frames |
| 14–16 | Ring proximal, intermediate and distal frames |
| 17–19 | Pinky proximal, intermediate and distal frames |
| 20 | Model palm centre |

The definitions originate in `lib/common/hand.py`; the drawn bone connections are in `lib/realtime/overlay.py`.

## 5. Features available to your recognizer

`update(features)` receives a `HandFeatures` object with these fields:

| Field | Meaning |
| --- | --- |
| `frame_id`, `timestamp_s` | Frame identifier and capture time |
| `hand_id`, `handedness`, `segment_id` | Hand identity and continuity metadata |
| `coordinate_frame` | Reference coordinate system |
| `valid` | True for samples dispatched by the engine |
| `landmarks_world_mm` | Read-only `(21, 3)` raw XYZ coordinates, mm |
| `landmarks_normalized` | Read-only `(21, 3)` wrist-relative coordinates divided by palm width |
| `palm_position_world_mm` | Read-only `(3,)` coordinates of landmark 20, mm |
| `palm_velocity_world_mm_s` | Read-only `(3,)` palm velocity, mm/s, or `None` on the first valid sample after reset |

The normalization is exactly:

```text
palm_width = norm(points[8] - points[17])
normalized_points = (points - points[5]) / palm_width
```

This removes translation and scale. It does **not** rotate the hand into a local palm frame or mirror left/right hands. Orientation is preserved. A degenerate palm width causes the engine to reset and skip that hand for the frame.

Velocity uses consecutive valid palm positions divided by their actual time difference. It is unsmoothed. `None` means insufficient history; a zero vector means a valid measured zero displacement. Handle these cases separately.

Use the feature that matches the task:

- **Number 1/2/3:** start with normalized hand geometry and agreed finger combinations.
- **Thumbs up/down:** use hand shape plus direction relative to the agreed reference frame. Normalizing away all rotation would erase useful directional information.
- **Swipe:** use raw palm positions and timestamps. Wrist-relative coordinates remove whole-hand translation and cannot alone describe a swipe trajectory.
- **Click:** use the feature corresponding to the selected physical action, such as normalized fingertip distance or index-finger bending over time.

The current factory calibration uses the left camera as its reference. The word `world` does not mean a fixed room coordinate system. There is no gravity alignment, display-mirror correction or camera-motion compensation in this interface. Define what screen-left and screen-up mean before implementing directional gestures. Do not independently flip axes in each recognizer.

Arrays are supplied as read-only values. Use `.copy()` if a local algorithm needs a mutable buffer; never modify shared input arrays in place.

## 6. Implement a recognizer

### 6.1 Minimal file template

For example, save the following skeleton as `lib/gestures/recognizers/number_one.py`. It is importable but intentionally recognizes nothing until `_matches` is implemented. Keep the future import for annotations when using the project's Python 3.9 environment.

```python
from __future__ import annotations

from lib.gestures import GestureProposal, HandFeatures


class NumberOneRecognizer:
    def __init__(self, hold_s: float = 0.15):
        self.hold_s = hold_s  # Illustrative value; validate it on recorded data.
        self._started_at = None

    def reset(self) -> None:
        self._started_at = None

    def _matches(self, features: HandFeatures) -> bool:
        # TODO: implement the team's agreed number-1 geometry.
        return False

    def update(self, features: HandFeatures) -> GestureProposal | None:
        if not self._matches(features):
            self.reset()
            return None

        if self._started_at is None:
            self._started_at = features.timestamp_s

        elapsed = features.timestamp_s - self._started_at
        phase = "active" if elapsed >= self.hold_s else "candidate"
        return GestureProposal(
            gesture="number_1",
            kind="static",
            phase=phase,
            score=1.0,  # A rule match indicator, not a calibrated probability.
            started_at_s=self._started_at,
        )
```

This demonstrates hold-time confirmation and release on mismatch. It does not supply a validated finger rule or hysteresis thresholds. While a static pose remains confirmed, return `active` on every valid frame; returning `None` makes it disappear from the output snapshot.

### 6.2 Proposal fields and allowed phases

| Field | Contract |
| --- | --- |
| `gesture` | One supported name from the table below |
| `kind` | `"static"` or `"dynamic"`, matching the gesture name |
| `phase` | One of the phases allowed for that kind |
| `score` | Finite value from 0 to 1; default 1.0; scores across algorithms are not assumed comparable |
| `started_at_s` | Optional finite start time from the same clock; must not be later than the current frame |

| Names | Kind | Allowed phases | Output-producing phase |
| --- | --- | --- | --- |
| `thumbs_up`, `thumbs_down`, `number_1`, `number_2`, `number_3` | `static` | `none`, `candidate`, `active` | `active` |
| `swipe_left`, `swipe_right`, `single_click` | `dynamic` | `none`, `candidate`, `completed` | A new `completed` edge |

Return `None` when unmatched. `candidate` is useful inside a recognizer but is not included in the public `states` or `events`. The engine validates proposals; a wrong name, incompatible kind/phase, nonfinite score or future start time raises an exception.

### 6.3 Dynamic gesture lifecycle

A dynamic recognizer should implement an explicit sequence such as:

```text
ready → action in progress → action completed → waiting for release/rearm → ready
```

For example, if the team chooses a pinch-and-release click, completion should occur only after the required closing and reopening sequence. Holding a pinch must not generate repeated clicks. This is an example of a lifecycle, not a decision that pinch is your final click definition.

Keep the start timestamp and bounded trajectory history inside the recognizer. Use seconds, not a fixed count of frames. Use a bounded `deque` or a time-limited buffer rather than appending indefinitely. Clear all history and pending actions in `reset()`.

The engine only suppresses consecutive `completed` proposals with the same gesture name from the same recognizer instance. Returning `None`, `none` or `candidate` clears that completion latch; changing the completed gesture name also produces a new edge. This filter does not enforce a physical release or a cooldown. Your recognizer must enforce those conditions before completing another action.

### 6.4 What happens on tracking loss

The engine calls `reset()`, discards the affected hand's recognizer instances and clears previous features when:

- the hand is omitted or explicitly invalid;
- its segment ID or handedness changes;
- its valid sample interval exceeds `max_gap_s` (default 0.25 seconds);
- feature extraction fails, for example because palm width is degenerate.

Factories create fresh instances when a usable hand returns. Do not store hand-specific state in global variables or shared class attributes. After reset, velocity is `None` until another consecutive valid sample is available.

The gap check runs on the next `update`; the engine is not a background timer. If the entire capture stream stops, an application that must clear a displayed pose immediately needs its own stream timeout. A frame containing no hands is different from receiving no frames at all.

## 7. Register the implementation

Edit `lib/gestures/registry.py` after creating your recognizer file:

```python
from .engine import GestureEngine
from .recognizers.number_one import NumberOneRecognizer

RECOGNIZER_FACTORIES = (NumberOneRecognizer,)


def build_gesture_engine() -> GestureEngine:
    return GestureEngine(recognizer_factories=RECOGNIZER_FACTORIES)
```

A factory takes **zero arguments** and returns a fresh recognizer. A class with a zero-argument constructor works directly. To configure parameters, use a factory function:

```python
from .recognizers.number_one import NumberOneRecognizer


def make_number_one():
    return NumberOneRecognizer(hold_s=0.20)


RECOGNIZER_FACTORIES = (make_number_one,)
```

Do not use `RECOGNIZER_FACTORIES = (NumberOneRecognizer(),)` or a lambda returning the same shared instance. The engine must be able to create separate state for each hand and recreate it after resets. Read hand identity from `features`, not factory arguments.

To adjust the gap threshold, pass `max_gap_s=...` when constructing the engine in `build_gesture_engine()`. There is no dedicated CLI flag for this value. Choose it using measured capture/tracking timing; the default is an interface safeguard, not a validated optimum. Restart the process after changing the registry.

One recognizer returns at most one proposal per hand per frame. A combined swipe recognizer can choose left or right; a combined number recognizer can choose 1, 2 or 3. If you need independent simultaneous proposals, use separate recognizers.

## 8. Consume results

### 8.1 Result schema

`GestureResult` has `frame_id`, `timestamp_s`, `states` and `events`. Call `to_jsonable()` before JSON serialization. An illustrative result after actual algorithms are implemented is:

```json
{
  "schema_version": "gesture_result_v1",
  "frame_id": 120,
  "timestamp_s": 4.012,
  "states": [
    {"hand_id": 1, "gesture": "number_1", "score": 0.9, "since_s": 3.5}
  ],
  "events": [
    {"event_id": 17, "hand_id": 1, "gesture": "swipe_left", "timestamp_s": 4.012,
     "score": 0.85, "started_at_s": 3.7}
  ]
}
```

- `states` is a complete snapshot of active static poses. Remove an old pose when it is absent from the next snapshot. There is no separate exit event.
- `since_s` is copied from the recognizer's `started_at_s`; it can be null. The engine does not infer a hold-start timestamp automatically.
- `events` contains newly emitted dynamic actions for this update only. Its `timestamp_s` is the completion frame's time.
- Event IDs increase for the lifetime of one engine object and are not restarted by `engine.reset()`. A new engine or process starts a new sequence, so use an application session ID as well if results from multiple runs are combined.
- Static poses and dynamic events can coexist, even for the same hand. Decide application command priorities downstream.

### 8.2 Python callback in the realtime loop

The CLI configures capture and runtime for you. For an existing Python integration that already has a `capture` and `runtime`, pass the engine and callback explicitly:

```python
from lib.gestures.registry import build_gesture_engine
from run_yolo_obb_umetrack_realtime import run_capture_loop


def run_with_gestures(capture, runtime):
    def on_result(result):
        poses = {state.hand_id: state.gesture for state in result.states}
        # Replace the application's current pose snapshot with poses.
        for event in result.events:
            print(event.event_id, event.hand_id, event.gesture)
        # UI/AR command dispatch belongs here or in a downstream consumer.

    return run_capture_loop(
        capture,
        runtime,
        gesture_engine=build_gesture_engine(),
        on_gesture_result=on_result,
        json_output=False,
        preview=False,
    )
```

This function expects the existing initialized tracking objects; it is not a standalone camera setup script. `on_gesture_result` requires a non-null engine. It is called once per processed frame, including empty results, before optional JSON output and preview.

The callback runs synchronously. Keep it short; send slow UI/network work to an appropriately bounded application queue. Exceptions from recognizers or the callback propagate out of the loop, which closes the capture. Do not rely on the engine to silently recover a broken plugin or retry a partially processed frame; fix the error and reset before starting a fresh sequence.

### 8.3 Conflict policy

For each hand:

- If active static proposals name different gestures, the engine outputs no static state for that hand in that frame.
- If newly eligible dynamic completions name different gestures, it outputs no dynamic event for that hand in that frame.
- Multiple proposals for the same name collapse to one result, using the first registered matching proposal's score and start time.
- Scores are not used to rank conflicting algorithms.

Dynamic conflict suppression happens after completion-edge filtering. Suppressed proposals still advance their recognizers' completion latches; they are not queued for later emission. Avoid duplicate ownership of the same gesture and test pairs of likely-conflicting gestures together.

## 9. Test and debug

Run the shared interface checks from the repository root:

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_gesture_interface.py'
```

For a gesture-specific test, construct a `GestureEngine((YourRecognizer,))` and feed timestamped `TrackingFrame` samples in order. Include valid palm geometry, not all-zero arrays. Use the same feature pipeline in tests and live recognition. Also test both hands together to reveal accidental shared state.

Each gesture owner should cover:

| Scenario | Expected check |
| --- | --- |
| Intended gesture | Correct static state or exactly one dynamic event |
| Hold the pose/action | Correct persistence; no repeated click/swipe |
| Release and perform again | A second intentional action can be recognized |
| Other planned gestures | No unwanted overlap or false activation |
| Natural motion and transitions | No accidental commands |
| Hand disappears during action | Pending action is cancelled |
| Hand returns or segment changes | Old motion is not connected to the new segment |
| Variable frame intervals | Behaviour depends on elapsed seconds |
| Left and right hands together | Independent state and histories |

Keep real recordings separated by person or recording session for evaluation; do not split adjacent frames from one recording across training and test sets. Measure false triggers, misses, duplicate events and recognition delay in addition to any classification accuracy. Synthetic interface tests only verify software contracts.

| Symptom | Check |
| --- | --- |
| No `gestures` key in JSON | Add both `--gestures` and `--json-output` |
| Empty results | Check registry, adapter validity and whether your recognizer reaches `active`/`completed` |
| Static pose vanishes after one frame | Return `active` on every frame while confirmed |
| First-frame velocity is `None` | Expected after creation/reset; collect another valid sample |
| Frequent resets | Inspect tracking health and actual timestamp gaps versus `max_gap_s` |
| Repeated clicks during a hold | Implement physical release/rearm inside the recognizer |
| Left/right appears reversed | Check coordinate and display-mirror conventions centrally |
| Scores look high but nothing is emitted | Check conflicting proposals; scores do not resolve conflicts |
| Constructor/factory error | Register a zero-argument factory, not an instance |
| Timestamp/frame ID error | Use a monotonically increasing stream or reset before a new sequence |
| Array write error | Inputs are read-only; copy before mutation |

## 10. Team decisions and handoff checklist

Freeze these definitions before tuning thresholds:

| Gesture | Definition still needed |
| --- | --- |
| Swipe left/right | Camera/screen direction, permitted hand shape, displacement/time bounds, diagonal tolerance and rearm condition |
| Single click | Pinch-and-release, index bend-and-release, or forward tap; select one physical action for V1 |
| Thumbs up/down | Conditions on other fingers, directional reference and allowed tilt |
| Number 1/2/3 | Exact finger combinations, thumb position and permitted orientation |

For each implementation, submit the recognizer file, factory registration, parameter defaults with units, a brief description of its state machine, and tests with positive and negative examples. Document any assumptions about handedness or camera position. Keep thresholds configurable and identify which values have actually been evaluated on T265 data.

The integration owner maintains the shared schema/features and checks multi-gesture conflicts. Gesture owners implement detection logic. The application owner maps states/events to actions. This lets each recognizer evolve while preserving one realtime entrypoint for the team.
