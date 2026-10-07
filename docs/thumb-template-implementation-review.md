# Thumb recognizer: template implementation and manual review

Date: 2026-09-30. Starting commit: `378e231` (Commit2: Integrate thumbs rules).

## Outcome

The existing thumbs implementation was already in the correct directory and registered. This follow-up aligns its explicit API with the shared template, exposes reusable geometry through the shared feature module, and adds contract tests. It does not create a second recognizer or a second camera pipeline.

The authoritative contract is `docs/realtime-gesture-interface.md`, especially Sections 2, 6, 7 and 9, together with `lib/gestures/recognizers/template.py`. Both are preserved. The other four local design guides were reviewed to retain feature conventions and keep planned training work separate from live recognition.

## Files changed in this follow-up

| File | What changed | Why / effect |
| --- | --- | --- |
| `lib/gestures/recognizers/thumbs.py` | Added postponed annotations, explicit `update(features: HandFeatures) -> GestureProposal | None` and `reset() -> None`, typed config, named proposal arguments, and rejection of whitespace-only frame names | Matches the template's API and Python 3.9 annotation pattern; makes the output contract explicit |
| `lib/gestures/features.py` | Added `extract_hand_geometry(features)` | Gives live recognizers a shared feature entry point, delegating to the existing geometry implementation instead of duplicating formulas |
| `tests/test_thumbs_recognizer.py` | Added four tests; suite now has 12 | Checks proposal phases/reset, read-only input preservation, exact live/offline geometry parity, irregular timing/invalid-hand recovery and sideways rejection |
| `docs/thumb-gesture-classifier.md` | Updated feature ownership and validation status | Reflects the current implementation and links to this review |
| `docs/README-thumbs-integration-comparison.md` | Updated shared-helper description, test status and obsolete merge advice | The merge is complete; the old `AA` conflict instructions no longer apply |
| `docs/thumb-template-implementation-review.md` | New: this file | Manual review checklist, architecture, compliance mapping and validation limits |

The registry already contains the correct zero-argument class factory, so it needs no further change. No changes were needed to the engine, schema, tracking adapter, template, realtime entrypoint, training scripts or model weights. Existing mathematical thresholds and feature-vector versions remain the same.

## How this follows the template

| Shared guide requirement | Implementation |
| --- | --- |
| Recognizer under `lib/gestures/recognizers/` | `thumbs.py`, class `ThumbsRecognizer` |
| Receive one hand's `HandFeatures` | Typed `update(features)` |
| Return one proposal or `None` | `thumbs_up` / `thumbs_down`, `kind="static"`; no match returns `None` |
| Confirm static poses over elapsed seconds | `candidate` until the hold duration, then `active` on every matching frame |
| Release on mismatch | Clears pending/active state |
| Reset all gesture history | `reset()` clears candidate and start time |
| Fresh factory instance for each hand | Existing `(ThumbsRecognizer,)` in `registry.py` |
| Shared feature calculations | `features.extract_hand_geometry` delegates to one geometry implementation |
| No camera, drawing, AR or diagnostic parsing in recognizer | All remain outside the recognizer |
| Do not mutate shared arrays | Geometry reads raw landmarks; covered by tests |
| Configurable parameters and explicit convention | Existing `ThumbConfig`; default camera up `(0,-1,0)` in `left_camera` |
| Camera-free `TrackingFrame` tests | Synthetic shared-engine tests, including two simultaneous hands |

The shared geometry helper is an intentional reuse layer. The formulas stay in `lib/landmark_features/geometry.py` so the offline exporter and live recognizers cannot acquire different definitions of curl or palm-local coordinates. The V1 `HandFeatures` schema is not extended, and base normalization/velocity calculations do not change. Other developers can import the helper from `lib.gestures.features`; they should not copy the equations into their own recognizers.

## Actual runtime path

```mermaid
flowchart TD
    A[Existing ROI and UmeTrack tracking] --> B[TrackingAdapter]
    B --> C[GestureEngine and shared HandFeatures]
    R[registry.py: ThumbsRecognizer factory] -. configures .-> C
    C --> D[Independent ThumbsRecognizer for each hand]
    D --> E[features.extract_hand_geometry]
    E --> F[Existing landmark_features.geometry formulas]
    F --> G[Existing thumbs.classify_features rules]
    G --> H[Recognizer hold / release state]
    H --> I[GestureProposal or None]
    I --> J[Engine result: states and events]
    J --> K[Existing JSON / callback]
```

The public `states` output contains confirmed static poses only; candidates are internal. Thumbs produce no dynamic events. `GestureEngine()` is still empty by default; `build_gesture_engine()` loads the registered recognizers.

## Existing mathematics retained

- Four curled non-thumb fingers, a sufficiently straight thumb, and normalized thumb/palm/index separation gates.
- Direction from raw landmarks: `d = unit(p0 - p6)`; `q = dot(d, up)`.
- Initial direction threshold: up at `q >= 0.70`, down at `q <= -0.70`, provided shape gates pass.
- Default confirmation: 0.12 seconds. Engine gap-reset policy remains separate.
- Shared normalized coordinates preserve rotation; offline coordinate model vectors use the palm-local frame. They are not interchangeable.
- Camera-relative up does not estimate gravity. Thresholds remain provisional.

## Where teammates implement their logic

Create a separate module from `recognizers/template.py`, implement `update` and `reset`, test it with `TrackingFrame`, then append its class/factory to the registry. Suggested names such as `swipe.py`, `click.py` and `numbers.py` are future files, not implemented by this change.

Use shared geometry for shape calculations and the existing palm positions/timestamps for motion. Keep gesture-specific decisions and bounded history in each recognizer. The shared engine handles hand continuity and resets. New gesture labels outside the existing supported set require a coordinated schema update.

Test competing gestures together: conflicting static labels for the same hand suppress that hand's static output. Scores do not select a winner.

## Validation

- `test_thumbs_recognizer.py`: 12 passed.
- `test_thumb_gestures.py`: 16 passed.
- `test_gesture_training_pipeline.py`: 8 passed (feature/dataset checks; no model fitting).
- `test_gesture_interface.py`: 6 passed; 2 realtime-hook tests errored during import because this Python environment lacks `pytorch3d`. They did not reach their assertions. Rerun the suite in the team's configured tracking environment.
- `git diff --check`: passed.

Tests use Python 3.11 on this machine; Python 3.9 was not executed. Camera capture, YOLO/UmeTrack inference, training and real-recording accuracy/latency were not run. Synthetic tests establish software behaviour, not reliable recognition on participants.

Total: 42 passing tests and 2 dependency-blocked test errors. No packages were installed or interface tests weakened to hide those errors.

## Manual review order

1. Compare the recognizer's signatures, `reset()` and proposal construction with the supplied template.
2. Inspect `extract_hand_geometry` in `features.py`: it delegates to the same offline formulas and leaves the base extractor unchanged.
3. Check `registry.py` still registers the class, not a shared instance.
4. Review the four new tests and their expected outputs.
5. Read the current thumb guide and the comparison guide; the preserved interface guide's empty-registry wording describes the pulled baseline.
6. Agree physical gesture definitions and camera orientation with the team before recording or calibrating thresholds.

No files were staged, committed or pushed by this follow-up.
