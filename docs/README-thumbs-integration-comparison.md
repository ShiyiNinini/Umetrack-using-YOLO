# Pulled interface vs our thumbs integration

## Purpose and scope

Keep the team's pulled documentation as a historical baseline, and describe our additions separately here. The baseline is incoming commit `2ec83c52b83ae0e672cd6924d8c4e13bff8dd04b` (`2ec83c5`). This comparison originated before the merge was committed. The template-alignment follow-up is documented in [the manual review summary](thumb-template-implementation-review.md).

`README.md` and `docs/realtime-gesture-interface.md` are restored to that incoming commit's contents. Their statement that the registry is empty describes the pulled baseline. **Our current working code registers thumbs when `--gestures` is enabled.** Restoring documentation does not roll back that implementation. Other incoming files and all Python code are left as they were for this documentation-only change.

## 1. What changes in behaviour?

| Area | Pulled main baseline | Our implemented addition | Consequence |
| --- | --- | --- | --- |
| Camera, ROI and landmarks | T265, YOLO OBB and UmeTrack tracking | Reuses the same upstream pipeline | No second camera loop or new landmark model |
| Gesture activation | Optional `--gestures` hook | Uses the same flag | Without the flag, gesture processing stays off |
| Registry | Empty recognizer factory list | Registers `ThumbsRecognizer` | Enabling gestures can now produce thumb states |
| Hand handling | Per-hand features, identity and independent recognizer instances | Same thumb class instantiated separately for each hand | Left and right can report different gestures simultaneously |
| Features | Raw 21 landmarks, wrist-relative scaled landmarks, palm position and velocity | Computes angles, curls, distances and thumb direction from raw landmarks | Mathematical rules fit inside the supplied interface |
| Recognition | Template and output contract, no gesture algorithm | Existing thumb rules connected through `update()` and `reset()` | Produces static candidate/active proposals |
| Timing | Engine manages continuity, invalid tracking and reset conditions | Recognizer manages pose confirmation and release | A valid pose must persist before it becomes active |
| Results | Shared states/events schema, JSON/callback hook | Thumbs populate static states after confirmation | No new gesture text overlay; thumbs do not emit dynamic completion events |
| Training | Interface dispatches recognizers; it does not train a model | Retains our offline dataset and SVM/MLP tools | Training remains a separate, optional phase |

The pulled model default is `pipeline2`; ROI boxes require `--show-yolo-boxes`. Those are incoming changes, not changes caused by the thumbs recognizer.

## 2. Architecture comparison

### A. Pulled baseline

```mermaid
flowchart TD
    C[T265 stereo capture] --> Y[YOLO hand ROI]
    Y --> U[UmeTrack: 21 landmarks per hand]
    U --> V[Existing tracking preview]
    U --> A[TrackingAdapter when gestures enabled]
    A --> E[GestureEngine and shared HandFeatures]
    E --> R[Empty recognizer registry]
    R --> O[Empty gesture states and events]
```

The interface is ready to host algorithms. Empty output from an empty registry does not measure recognition accuracy.

### B. Working implementation with our mathematical logic

```mermaid
flowchart TD
    C[T265 stereo capture] --> Y[YOLO hand ROI]
    Y --> U[UmeTrack landmarks]
    U --> V[Existing tracking preview]
    U --> A[TrackingAdapter when gestures enabled]
    A --> E[GestureEngine: validity and continuity]
    E --> L[ThumbsRecognizer instance: left hand]
    E --> R[ThumbsRecognizer instance: right hand]
    L --> G[Reusable stateless geometry and thumb rules]
    R --> G
    G --> H[Independent pose hold state in each instance]
    H --> P[Static proposals]
    P --> S[Engine resolves proposals]
    S --> O[Gesture states through JSON or callback]
```

There is no extra left/right classification model. The tracking interface already carries hand identity and handedness. Both instances use the same mathematical rules, while their timing state remains separate.

## 3. What the mathematical logic does

Start with raw `HandFeatures.landmarks_world_mm` in the declared coordinate frame. The UmeTrack index layout is not interchangeable with other libraries' landmark numbering:

| Part | Landmark indices |
| --- | --- |
| Wrist / palm landmark | 5 / 20 |
| Thumb chain | 6 → 7 → 0 |
| Index chain | 8 → 9 → 10 → 1 |
| Middle chain | 11 → 12 → 13 → 2 |
| Ring chain | 14 → 15 → 16 → 3 |
| Pinky chain | 17 → 18 → 19 → 4 |

For each valid hand:

1. Calculate joint angles with the clipped dot-product angle formula. Straight joints have angles near 180 degrees.
2. Calculate finger curl and fingertip-to-base distance divided by finger path length. Require all four non-thumb fingers to pass the curled-finger gates.
3. Require a sufficiently straight thumb and sufficient palm-width-normalized separation from the palm centroid and index fingertip.
4. Calculate `d = unit(p0 - p6)` and `q = dot(d, unit(up))`. After all shape gates pass, `q >= 0.70` means thumbs up and `q <= -0.70` means thumbs down. Other directions are unmatched.
5. Confirm the same label for the configured hold duration, initially 0.12 seconds. Release or a different label clears/restarts confirmation.

The default up vector is `(0, -1, 0)` in `left_camera`: camera up, not measured gravity. Camera rotation must be handled consistently. Thresholds are provisional and require real examples. A rule proposal's `score=1.0` indicates a match, not a learned probability.

The shared engine resets recognizer state on tracking loss, missing hands, segment/handedness changes and excessive time gaps. Its `max_gap_s` owns live gap policy. `ThumbConfig.max_gap_seconds` belongs to the retained offline exporter and does not configure the engine.

## 4. Important feature differences

| Representation | Definition | Use |
| --- | --- | --- |
| Raw landmarks | Original 21 × 3 positions in millimetres in the declared frame | Starting point for thumb geometry and orientation |
| Shared `landmarks_normalized` | `(points - p5) / norm(p8 - p17)`; preserves rotation | Team interface's normalized positions |
| Our local normalized landmarks | Translation, palm-width scaling and rotation into a palm-local basis | Versioned coordinate model inputs |
| Shared palm position | Landmark 20 | Shared palm motion calculations |
| Thumb palm-distance reference | Centroid of landmarks 5, 8, 11, 14 and 17 | Thumb shape gate |

**Do not substitute the shared normalized array for the local normalized array.** They have the same shape but different meanings. The thumb adapter deliberately starts from raw points so existing feature formulas stay consistent.

Both hands use the same vector builder. Local coordinate vectors are not automatically mirrored, so training and evaluation need examples from both hands.

## 5. Which files implement what?

Paths below are relative to the repository root.

| File | Ownership/status | Purpose |
| --- | --- | --- |
| `lib/gestures/schema.py` | Pulled framework | Shared input, proposal and result contracts |
| `lib/gestures/tracking_adapter.py` | Pulled framework | Converts accepted tracking results into per-hand samples |
| `lib/gestures/features.py` | Pulled framework plus local helper | Shared normalization/palm motion; extract_hand_geometry delegates to the existing offline formulas |
| `lib/gestures/engine.py` | Pulled framework | Per-hand dispatch, continuity/reset policy and proposal resolution |
| `lib/gestures/recognizers/template.py` | Pulled framework | Template for each teammate's recognizer |
| `lib/gestures/recognizers/thumbs.py` | Our new integration | Adapts existing thumb mathematics to `update(HandFeatures)` and `reset()` |
| `lib/gestures/registry.py` | Our modification to pulled code | Adds the thumb recognizer factory |
| `lib/gestures/__init__.py` | Our merge resolution | Exposes shared interface types and retained offline thumb APIs together |
| `run_yolo_obb_umetrack_realtime.py` | Pulled hook; our help-text edit | Existing opt-in hook runs the registry; our edit describes registered thumbs |
| `lib/landmark_features/geometry.py` | Earlier local implementation, reused | Angles, curl, distances and palm-local coordinates |
| `lib/gestures/thumbs.py` | Earlier local implementation, retained | Threshold config, stateless rules and offline `GesturePipeline` |
| `lib/landmark_features/vector.py` | Earlier local implementation, retained | Versioned `geometry12`, `coordinates64` and `combined75` model inputs |
| `tools/classify_thumb_gestures.py` | Earlier local implementation, retained | Exports per-hand features and rule predictions from tracking JSONL |
| `lib/gestures/dataset.py`, `tools/prepare_gesture_dataset.py` | Earlier local implementation, retained | Join human annotations to features and prepare split datasets |
| `lib/gestures/training.py`, `tools/train_gesture_model.py` | Earlier local implementation, retained | Train/evaluate SVM or MLP later |
| `tests/test_thumbs_recognizer.py` | Our integration tests; see latest review summary for results | Synthetic coverage for shared-engine thumb recognition and resets |

The offline `GesturePipeline` is not registered inside the live engine. It remains a feature-export path and has its own frame-discontinuity policy. Live frame IDs must increase but need not be consecutive; live confirmation uses elapsed time.

## 6. Dataset collection and training still fit the plan

```mermaid
flowchart TD
    P[Four teammates agree labels and recording protocol] --> C[Record participants performing gestures and other poses]
    C --> T[Compatible tracking capture or replay through ROI and UmeTrack]
    T --> J[Tracking JSONL with per-hand landmarks]
    J --> F[Offline geometry and versioned feature vectors]
    C --> A[Human labels with hand and frame intervals]
    F --> D[Dataset preparation]
    A --> D
    D --> S[Participant-separated train / validation / test]
    S --> M[SVM or MLP training]
    M --> E[Evaluate accuracy, errors and deployment cost]
    E -. Future implementation .-> R[Learned recognizer using the same shared interface]
```

Use compatible raw recordings; a video showing only a landmark visualization is not a substitute for the required tracking inputs. The current stereo replay format is not a general importer for arbitrary internet videos. Coordinate extraction and human annotation must refer to the same frame/hand identities.

Keep the four-person collection protocol in `docs/README-dataset-collection.md` and training instructions in `docs/gesture-model-training.md`. Collect both hands, varied participants and `other` poses. Use human labels rather than rule predictions as ground truth. Keep each participant within one split. Invalid tracking is excluded rather than taught as a gesture.

Input choices remain `geometry12` (12 geometric values), `coordinates64` (63 local coordinates plus up cosine), and `combined75` (63 local coordinates plus 12 geometric values). These are thumb-oriented features. Other gestures may require a jointly versioned schema extension. No learned model is wired into the live registry yet, and this integration creates no trained weights.

## 7. Possible next work — not implemented

| Idea | Why it matters | Where it would fit |
| --- | --- | --- |
| Capture/export timestamp alignment | Live time is nested at `gestures.timestamp_s`, but the offline CLI's `--timestamp-key` reads top-level fields only | Recorder/export adapter; do not assume dotted keys work |
| Real-data threshold calibration | Synthetic shapes do not establish recognition accuracy | Thumb config plus labeled validation recordings |
| Learned recognizer backend | Compare rules against trained SVM/MLP using a fixed feature contract | New recognizer loaded through the same registry |
| Gesture labels in preview | Current gesture results are JSON/callback outputs | Optional display layer |
| Shared curl/angle fields | Multiple gesture owners may need identical formulas | Team-agreed shared schema extension reusing existing geometry |
| Cross-gesture conflict evaluation | Different static labels proposed simultaneously for one hand are suppressed by the engine, not ranked by score | Joint recordings and integration tests as teammates register recognizers |
| GPU training environment | Potentially useful for later neural experiments | Optional offline training environment; not needed for the mathematical rules |

Do not treat nominal recording FPS as measured processed-frame time. Until timestamps are aligned, any `--fps` timing approximation must be documented.

## 8. Validation and Git status

At the original documentation stage only source/syntax checks had been performed.
The 2026-09-30 template-alignment follow-up now includes camera-free tests; see
[the manual review summary](thumb-template-implementation-review.md) for results.
Camera capture, trained-model deployment and real-recording accuracy remain unvalidated.

The earlier merge conflict is resolved: the inspected branch contains merge commit
`ffeb798` and integration commit `378e231`, and was clean before this follow-up.
The old instruction to stage an `AA` initializer no longer applies. This follow-up
does not commit or push changes.

## 9. How to read the documentation now

| Document | Meaning |
| --- | --- |
| `README.md` | Preserved pulled project overview |
| `docs/realtime-gesture-interface.md` | Preserved pulled interface specification and baseline status |
| `docs/README-thumbs-integration-comparison.md` | This comparison: baseline, working additions and future ideas |
| `docs/thumb-gesture-classifier.md` | Detailed local thumb integration and later execution instructions |
| `docs/README-dataset-collection.md` | Local team collection workflow |
| `docs/gesture-model-training.md` | Local offline preparation/training workflow |

The preserved shared guides intentionally retain their original status wording. Use this comparison and the local thumb guide to understand what is currently added on this branch.
