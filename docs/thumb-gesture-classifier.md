# Thumbs up/down in the shared realtime gesture interface

This guide supersedes the earlier standalone thumb implementation summary.
The team's shared interface is now the realtime integration path. Dataset
preparation and training remain optional offline tools.

## Architecture

```mermaid
flowchart TD
    T[T265 ? YOLO ROI ? UmeTrack] --> A[TrackingAdapter]
    A --> E[GestureEngine]
    E --> L[ThumbsRecognizer for hand 0]
    E --> R[ThumbsRecognizer for hand 1]
    L --> G[Shared raw-landmark geometry and thumb rules]
    R --> G
    G --> P[Per-instance hold and release]
    P --> O[Static states in JSON or callback]
    T --> J[Tracking JSONL]
    J --> F[Offline geometry and versioned vectors]
    H[Human annotations] --> D[Dataset preparation]
    F --> D
    D --> M[SVM or MLP training later]
    M -. Future backend .-> G
```

Geometry/rules are stateless functions. The recognizer instances each own their
candidate label and start time. No extra camera loop or hand-side classifier is
introduced. The shared engine owns validity, hand continuity and gap resets.

## Responsibilities

| Component | Role |
| --- | --- |
| lib/gestures/recognizers/thumbs.py | New ThumbsRecognizer implementing update(HandFeatures) and reset() |
| lib/gestures/registry.py | Registers the class as a factory, creating fresh state for each hand |
| lib/landmark_features/geometry.py | One implementation of angles, curls, distances and palm-local coordinates |
| lib/gestures/thumbs.py | ThumbConfig, stateless classify_features, and retained offline GesturePipeline |
| lib/gestures/features.py | Shared normalization/palm motion plus extract_hand_geometry(HandFeatures), delegating to the existing geometry formulas |
| lib/landmark_features/vector.py | Versioned 12/64/75-value inputs for training and future model deployment |
| tools/classify_thumb_gestures.py | Offline feature export; does not open the camera |
| lib/gestures/__init__.py | Combined exports resolving the add/add merge conflict |
| tests/test_thumbs_recognizer.py | Synthetic tests for shared-engine recognition, resets, proposal contracts and live/offline geometry parity |

The old offline GesturePipeline remains available for dataset export and existing
callers. It is not registered inside the engine. It has its own conservative
frame-discontinuity policy; live recognition follows the shared engine contract
(strictly increasing frame IDs, gaps allowed, elapsed-time confirmation).

## Mathematical decision

For each valid hand, start with HandFeatures.landmarks_world_mm, not its normalized
array. Use the existing UmeTrack indices: wrist 5, thumb chain 6?7?0, and finger
chains 8?9?10?1, 11?12?13?2, 14?15?16?3, 17?18?19?4.

The rules require four curled fingers, a straight thumb and sufficient normalized
thumb-palm/index separation. For d=unit(p0-p6), compute q=dot(d,unit(up)).
Default q >= 0.70 is up; q <= -0.70 is down; intermediate directions are unmatched.
All shape gates must also pass. ThumbConfig holds the provisional thresholds.

- Return None and clear hold state on other or degenerate finger/palm geometry.
- Return a static candidate proposal while the pose is awaiting confirmation.
- After hold_seconds (default 0.12), return static active on every matching frame.
- Changing direction restarts confirmation; releasing the pose clears it.
- score=1.0 means a rule match, not a calibrated confidence probability.
- reset() clears pending/active state; the shared engine calls it on tracking loss,
  segment/handedness changes, missing hands, and time gaps above its limit.

The engine's max_gap_s controls live gap resets. ThumbConfig.max_gap_seconds still
controls the separate offline exporter. When changing the live policy, configure
GestureEngine(max_gap_s=...) explicitly; passing a ThumbConfig does not change it.

## Coordinate convention: do not silently change it

Default up is (0,-1,0) in the left_camera frame. This is native camera up, not
estimated gravity. A different coordinate-frame name raises an explicit error.
For another convention, register a zero-argument factory constructing
ThumbsRecognizer(up_world=..., coordinate_frame=..., config=...). The live
TrackingAdapter must use the same frame; a CLI flag for changing that frame has
not been added. Camera/display rotations must be accounted for centrally.

The team's landmarks_normalized is wrist-relative and palm-width-scaled but keeps
rotation. Our model vectors use a rotated palm-local frame. These arrays have
identical shape but different meanings: never substitute one for the other.
The existing model_input builder and raw-landmark geometry remain the common
training/deployment definition. The shared palm position is landmark 20; the
thumb distance uses a five-point centroid. Both definitions remain distinct.

## Running later

From the repository root and the working tracking environment, adapt this example:

```powershell
python run_yolo_obb_umetrack_realtime.py --calibration PATH_TO_CALIBRATION.json --model-choice pipeline2 --preview --show-yolo-boxes --gestures --json-output
```

The new registry contains thumbs by default when --gestures is enabled.
Without --gestures, the hook stays off. GestureEngine() itself remains empty;
build_gesture_engine() loads the registry. Other teammates can append factories.

Results appear at gestures.states; thumbs do not emit dynamic completion events.
No gesture text has been added to the image. Keep callbacks short. Different
simultaneous static proposals for one hand are suppressed by the shared engine,
not ranked by score; test overlap with number gestures as they are registered.

The incoming model default is pipeline2 and ROI boxes require --show-yolo-boxes.
Specify best_v4 explicitly when comparing with old recordings from that model.

## Data and learned models

Follow docs/README-dataset-collection.md and docs/gesture-model-training.md.
Human labels, person-separated splits and fixed input schemas remain required.
The SVM/MLP scripts and training files are retained because they are not replaced
by a realtime dispatch interface. There are no new trained weights.

Capture timing remains an explicit follow-up: the live hook serializes time at
nested gestures.timestamp_s when enabled, while the offline CLI currently reads
only a top-level --timestamp-key. It does not support a dotted nested path. Use a
verified top-level timestamp/adapt the recorder later, or document the --fps
approximation. Do not treat nominal camera FPS as measured processed-frame time.

## Validation status

Template alignment on 2026-09-30 adds a typed update/reset contract and a shared
geometry entry point in lib/gestures/features.py. Twelve camera-free recognizer
tests passed in the repository using Python 3.11. Camera tracking,
model training and real-recording accuracy remain untested. See
[manual review summary](thumb-template-implementation-review.md) for the complete
validation result and changes. To repeat checks from the repository root:

```powershell
python -m unittest discover -s tests -p test_thumbs_recognizer.py -v
python -m unittest discover -s tests -p test_thumb_gestures.py -v
python -m unittest discover -s tests -p test_gesture_training_pipeline.py -v
python -m unittest discover -s tests -p test_gesture_interface.py -v
```

Also run the existing realtime/replay regression suites in the tracking environment
before a camera trial. Some shared-interface tests import tracking dependencies
although capture is mocked. Thresholds require calibration on real recordings.
