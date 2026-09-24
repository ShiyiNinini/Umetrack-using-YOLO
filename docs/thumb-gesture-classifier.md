# Summary of the thumbs-up/down implementation

## What changed

The implementation added **seven files** to the UmeTrack repository. It did
**not modify existing tracking code or model weights**. This summary is an
additional documentation deliverable, separate from those seven files.

The new code converts existing UmeTrack landmarks into mathematical features
and uses those features to recognize thumbs up and thumbs down. It includes an
offline command and a reusable interface for future realtime integration.

Repository reviewed:
`C:/Users/puawe/Downloads/Umetrack-with-YOLO-roi-main/Umetrack-with-YOLO-roi`

The file names below are relative to that repository root.

## Added files and their responsibilities

| Added file | What it does | Effect on your project |
| --- | --- | --- |
| `lib/landmark_features/geometry.py` | Defines UmeTrack landmark indices and calculates geometric features from a 21×3 landmark array. | Provides a common mathematical feature extractor that all four teammates can reuse. |
| `lib/landmark_features/__init__.py` | Exposes `extract_features`, `LANDMARK_INDEX`, `FINGER_CHAINS` and `FEATURE_VERSION`. | Lets other modules import the shared features from `lib.landmark_features`. It performs no tracking or classification by itself. |
| `lib/gestures/thumbs.py` | Contains threshold configuration, thumbs-up/down rules, input validity checks and per-hand confirmation state. | Adds the actual gesture decision layer after landmark extraction. |
| `lib/gestures/__init__.py` | Exposes `ThumbConfig`, `classify_features` and `GesturePipeline`. | Provides a convenient import interface for offline and future realtime callers. |
| `tools/classify_thumb_gestures.py` | Reads existing diagnostic JSONL and writes feature/prediction JSONL and CSV. | Lets you inspect and test gesture logic without starting YOLO, UmeTrack or the camera. |
| `tests/test_thumb_gestures.py` | Tests geometry, gesture rules, invalid input, temporal state, source landmark mapping and the command-line tool. | Checks implementation correctness using synthetic poses and temporary recordings. |
| `docs/thumb-gesture-classifier.md` | Documents the repository audit, formulas, assumptions, thresholds, usage and integration examples. | This is the detailed guide already open in your editor. |

## Important parts of the new code

### 1. Shared landmark geometry

In `geometry.py`, `extract_features(landmarks_world_mm)` accepts one hand's
21×3 array and returns:

- The original world landmarks in millimetres.
- Wrist-origin, palm-local coordinates normalized by palm width.
- Two bend angles, a curl value and an extension ratio for each non-thumb finger.
- The thumb angle and extension ratio.
- Thumb-tip distance from the palm centroid and index fingertip, divided by palm width.
- Thumb direction in both world and local coordinates.
- A feature-version identifier.

Invalid shapes, non-finite coordinates, zero-length bones and degenerate palm
frames raise an error. The gesture adapter converts these failures into an
`invalid` result.

The implementation uses **thumb tip = 0, wrist = 5, palm centre = 20**.
The older extraction plan listed a different, MediaPipe-style ordering. That
historical plan was not edited; the new code uses the actual UmeTrack ordering.

### 2. Mathematical gesture decisions

In `thumbs.py`, `ThumbConfig` stores adjustable thresholds. Its initial values
are starting points, not thresholds validated against your group's recordings.

`classify_features(features, up_world, config)` checks:

1. All four non-thumb fingers are sufficiently curled and not too extended.
2. The thumb is sufficiently straight.
3. The thumb tip is sufficiently separated from the palm centroid and index tip.
4. The thumb direction aligns with the supplied up or down direction.

For direction, it computes:

    d = (thumb_tip - thumb_intermediate) / length(thumb_tip - thumb_intermediate)
    q = dot(d, normalized_up_vector)

With the default direction threshold, a valid shape gives `thumbs_up` when
q ≥ 0.70 and `thumbs_down` when q ≤ −0.70. Otherwise it gives `other`.
The returned rule gates and reason explain the decision. No probability or
learned confidence score is generated.

The thumb extension ratio is exported for analysis, but the decision uses the
thumb angle as its straightness gate. This is the distinction described in the
paragraph selected in your editor.

### 3. Tracking validity and confirmation

`GesturePipeline.process_record(...)` adapts the current public diagnostic
format. It reads:

    record["diagnostics"]["hands"][hand_id]["landmarks"]

It requires a tracked, non-suspect hand with lifecycle `tracking` and valid
geometry. It emits a result for both hand slots on every input frame.

- `raw_label`: immediate mathematical decision.
- `label`: decision after the configured confirmation time, initially 0.12 seconds.
- `other`: a valid nonmatching pose, or a candidate still awaiting confirmation.
- `invalid`: missing, recovering, suspect or malformed tracking data.
- `stabilizing`: distinguishes a pending candidate from other valid poses.

Each hand has separate state. Missing/invalid tracking clears that hand's state.
Frame discontinuities, non-increasing timestamps and excessive time gaps restart
confirmation. A changed shape releases the previous gesture immediately.
Call `reset()` explicitly when restarting tracking or changing an identity
without an intervening invalid frame.

### 4. Offline export

The command-line tool requires an input JSONL file, separate JSONL/CSV output
paths, an up vector, a coordinate-frame name and either an explicit FPS or a
timestamp field containing seconds.

JSONL preserves valid raw/local landmark arrays, features, settings and decisions.
CSV contains scalar features and labels for plotting and threshold tuning.
Invalid samples have empty feature columns rather than fabricated zero values.

## How this connects to the existing pipeline

Existing tracking:

    Camera → YOLO ROI → UmeTrack → accepted landmarks and diagnostics

New offline path:

    Saved diagnostic JSONL → shared geometry → thumb rules → confirmation → JSONL/CSV

Future realtime path:

    Accepted frame result → GesturePipeline → label → overlay or AR application

The future realtime path is supported by the reusable adapter and documented
example, but it has **not been wired into the existing capture loop**. Running
your original realtime command therefore does not yet display gesture labels.

## Existing behaviour and files left unchanged

- YOLO detection, ROI construction and association.
- UmeTrack inference, skeleton skinning and pose estimation.
- Hand recovery and tracking-health decisions.
- Existing replay/realtime entrypoints and overlays.
- The existing tracking JSONL schema.
- Model weights and the neural image `FeatureExtractor`.

The new NumPy geometry module is a separate stage after tracking; it does not
replace the neural feature extractor inside UmeTrack or add a trained model.

## Verification and remaining work

At implementation time, **all 16 focused tests passed in the actual repository**.
They cover known angles, up/down/sideways directions, mirrored hands, selected
competing poses, translation/scale/rotation properties, malformed inputs,
independent hand state, resets, timestamps, configuration and offline export.
The landmark-order test checks the existing UmeTrack enum without importing
the model's heavy dependencies.

These tests establish software and mathematical behaviour, not real-camera
recognition accuracy. The supplied repository contained no diagnostic JSONL
recordings for calibration.

Still needed:

1. Collect and label real examples, including other gestures and transitions.
2. Tune thresholds and evaluate on held-out people or sessions.
3. Define whether up means camera/screen up or physical world up. The factory
   coordinate frame is anchored to the left camera, not automatically to gravity.
4. Connect the adapter to the capture loop and label overlay when ready.
5. Add AR action triggering separately; a continuously returned label should not
   trigger the same action on every frame.

For formulas, configuration examples and run instructions, read the existing
`docs/thumb-gesture-classifier.md` guide in the repository.
