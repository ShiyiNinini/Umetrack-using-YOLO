# Adaptive Crossing Recovery Design

## Goal

Reduce visible hand-recovery latency after two-hand crossings while retaining the normal 30-frame YOLO verification cadence and preserving the stable sibling hand.

## Evidence and Target

The `verify_interval=30` crossing log showed recovery gaps up to 40 processed frames. The `verify_interval=10` experiment reduced the longest observed gap to 30 frames and improved hand 1's median gap from 11.5 to 4 frames, but `missing_projection_observations` remained the dominant failure. The selected design therefore keeps the lower steady-state YOLO load of `verify_interval=30` and adds event-driven recovery.

Acceptance target:

- A hand with an explicit pose-health anomaly must request YOLO on the next processed frame instead of waiting for the next 30-frame verification boundary.
- When a valid stereo candidate is available, the affected hand should normally return within one forced detector attempt plus UmeTrack inference.
- The unaffected hand must remain tracked and must never be reset as a side effect.

## Existing Behavior Retained

- YOLO OBB remains the only discovery and recovery detector; MediaPipe/Palm is not introduced.
- UmeTrack remains responsible for continuous tracking and pose-based crop generation.
- Stable two-hand tracking continues to use `verify_interval=30`.
- One displayed hand continues to use `search_interval=10`; no displayed hands continue to run YOLO every processed frame.
- `max_anomalies=3` remains the fallback threshold.
- New or recovering hands still require valid detections and crop cameras in both stereo views.
- Existing stereo association, identity ownership, watchdog, and crop-camera geometry thresholds remain unchanged.

## Architecture

### 1. Per-hand suspect state

`ReplayRuntime` gains a per-hand `suspect_hands` set and a one-shot `force_detect_hands` set. A hand enters both sets only after a cheap pose-health check transitions it from healthy to suspect. This state is independent for hand 0 and hand 1.

The following conditions trigger suspicion:

- UmeTrack stops returning a previously tracked hand.
- More than 50 percent of projected landmarks lie outside the native image in either view.
- The wrist moves more than 150 mm from the previous processed pose in one frame.

Hand overlap alone is not an anomaly. A hand is not marked suspect merely because its OBB overlaps the other hand.
Malformed or non-finite pose payloads remain strict validation errors rather than recovery triggers.

### 2. Event-driven detector scheduling

`YoloTrackingCoordinator.should_detect` accepts the runtime's one-shot forced-recovery signal. If `force_detect_hands` is nonempty, the next processed frame runs YOLO regardless of the normal 30-frame verification boundary. The force is consumed when that detector attempt begins. If no early candidate is available, the hand remains suspect but another immediate force is not created; subsequent attempts follow the existing displayed-hand/search cadence. A new force is created only after the hand becomes healthy and later transitions to suspect again.

When no hand is suspect, the existing empty/one-hand/two-hand cadence remains unchanged.

### 3. Strict early seed eligibility

On a forced detector frame, a suspect or hidden hand may provide an early seed even if its coordinator lifecycle has not yet reached `RECOVERING`.

For bootstrap identity assignment, the suspect hand's stale pose is excluded while every non-suspect visible sibling pose remains available. This prevents the stale wrist from blocking a new candidate through the 150 mm relock gate while preserving temporal ownership for the healthy hand.

An early candidate is eligible only when:

- both views contain a valid `ObbDetection` for the same hand identity;
- stereo association and crop-camera construction pass the existing geometry gates;
- assignment does not steal the identity or stereo detections owned by the visible sibling;
- the seeded UmeTrack output produces finite landmarks and depth; and
- the existing projected-OBB watchdog returns `valid=True`.

### 4. Commit and fallback behavior

All associations, seed payloads, pose-health decisions, and watchdog results are preflighted before mutating coordinator, display, pose-map, or diagnostic state. A structurally valid early candidate may require a hand-scoped tracker-history reset before seeded inference; if its output is rejected, that affected history remains reset rather than attempting an unsafe rollback.

- Valid candidate: reset history only for the suspect hand, accept the seed, clear its anomaly streak and suspect flag, and restore it to `displayable_hands`.
- No candidate: retain the internal grace pose and continue the existing three-anomaly fallback. Do not reset either hand.
- Structurally valid candidate whose seeded UmeTrack output fails watchdog: reject it, reset only the affected hand, and move that hand to `RECOVERING`; the sibling remains untouched.
- Malformed detector, association, pose, or seed payload: raise the existing validation error before committing partial state.

## Data Flow

```text
stable UmeTrack frame
  -> cheap per-hand pose-health check
  -> healthy: keep normal 30-frame verify cadence
  -> suspect: schedule YOLO on next processed frame
      -> stereo associate detections
      -> preserve visible sibling ownership
      -> construct early crop-camera seed for suspect hand
      -> one UmeTrack track call
      -> watchdog seeded projection against accepted OBBs
          -> valid: hand-specific commit and redisplay
          -> no candidate: retain grace and original 3-strike fallback
          -> invalid seeded result: hand-specific recovery/reset
```

## Diagnostics

Each JSON frame record must expose enough information to distinguish scheduling delay from association failure:

- `forced_detection_hands`
- per-hand `pose_health_reason`
- per-hand lifecycle state and anomaly streak
- whether an early candidate was attempted, accepted, unavailable, or rejected
- the existing watchdog decision, associated OBBs, seeded hands, and bootstrap failures

All values remain JSON-native and finite.

## Testing

Tests must cover:

- stable two-hand tracking still detects on frames 0, 30, and 60;
- each pose-health condition schedules exactly one next-frame forced detector attempt;
- overlap without a health anomaly does not force YOLO;
- a valid suspect-hand stereo seed is accepted before three anomalies;
- the stale suspect wrist is excluded from bootstrap identity context while the sibling wrist is retained;
- an unavailable early candidate preserves the old internal grace pose and three-strike fallback;
- an invalid seeded result resets and recovers only the affected hand;
- a visible sibling is never reset, hidden, relabeled, or assigned the suspect hand's OBB;
- one-hand, two-hand, and both-hidden cadence behavior does not regress;
- diagnostics serialize with the new forced-recovery fields;
- malformed inputs fail before any tracker/coordinator/display mutation.

## Non-Goals

- Do not change YOLO model weights, confidence, image size, or device.
- Do not relax stereo geometry or identity thresholds in this change.
- Do not change the default `verify_interval`, `search_interval`, or `max_anomalies` values.
- Do not add asynchronous YOLO inference or change the RealSense capture implementation.
- Do not change overlay colors or rendering ownership.
