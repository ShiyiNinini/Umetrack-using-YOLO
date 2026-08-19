# YOLO OBB–UmeTrack Identity, Rendering, and Recovery Design

## Goal

Fix three observed realtime problems without adding MediaPipe or changing the
native T265 input contract:

1. A landmark set for a missing hand remains visible and drifts elsewhere.
2. A pink right-hand YOLO ROI can be paired with green left-hand landmarks,
   while the pink landmarks drift independently.
3. Realtime preview develops noticeable latency because YOLO is invoked too
   frequently during recovery.

The pipeline remains:

`T265 stereo Y8 -> YOLO OBB discovery/verification -> stereo association -> UmeTrack crop cameras -> UmeTrack pose tracking`

YOLO remains the only discovery and recovery detector in this entrypoint.

## Evidence and Root Causes

The 300-frame live trace contained 208 detector frames. It produced 55 frames
with one tracked hand and 236 with two tracked hands. Hand 0 accumulated 81
`missing_projection_observations` decisions and hand 1 accumulated 155.

The current implementation has three independent ownership decisions:

- YOLO detections carry class-derived left/right hints.
- stereo pairs are assigned integer hand IDs using temporal and geometric cost;
- the overlay selects green or pink solely from the integer hand ID.

After a dropout, the same physical hand can therefore be assigned a different
integer slot from the stale UmeTrack pose. The ROI and landmarks remain valid
arrays, but no longer have the same identity owner.

Separately, a pose is retained and rendered while repeated detector frames say
that no matching OBB exists. This produces a visible ghost track. Once either
hand enters `RECOVERING`, `should_detect()` currently returns true on every
frame, producing the observed detector hot loop and latency.

## Selected Design

The selected design combines three protections. Identity ownership is the
primary fix; render gating and recovery cooldown are safety mechanisms.

### 1. Persistent per-hand identity ownership

Each accepted hand ID owns one coherent bundle:

- stereo OBB pair;
- crop cameras;
- UmeTrack pose;
- projected landmarks;
- watchdog decision;
- lifecycle state.

An established `TRACKING` hand is reassociated primarily by wrist/world-point
continuity. A stereo pair whose two YOLO detections agree on the opposite hand
class must not replace that established identity. During close hand crossings,
temporal continuity remains authoritative unless both stereo views consistently
indicate the opposite class.

For an `ABSENT` or `RECOVERING` hand, a new seed requires:

- detections in both T265 views;
- a valid stereo geometry pair;
- agreement of the two YOLO class hints on the target hand ID;
- valid crop cameras and the existing seed projection/watchdog checks.

If the two views disagree on handedness, the candidate may verify an already
tracked hand through temporal continuity, but it cannot initialize a new hand.
This prevents a hand switch near the previous wrist location from stealing the
old identity.

### 2. Render only coherent, currently valid ownership

Tracking state and display state are separated:

- On a detector frame, ROI and landmarks are rendered together only when the
  same accepted hand association owns both.
- If a tracked hand has no matching stereo OBB on that detector frame, its ROI
  and landmarks are hidden immediately. Its internal pose may remain for the
  existing consecutive-anomaly grace period, allowing recovery from a brief
  detector miss without a visible ghost.
- On tracking-only frames, the last accepted ownership remains displayable
  while the lifecycle is `TRACKING`.
- When the anomaly threshold is reached, the hand pose is removed from
  `previous_poses`, only that hand's tracker history is reset, and its lifecycle
  becomes `RECOVERING`.

`tracked_hands` in diagnostics represents displayable, coherent tracks. An
optional internal retained pose must not be emitted as a tracked hand or drawn.
Colors remain stable: hand 0 is green/left and hand 1 is pink/right throughout
OBB labels, landmarks, JSON, and lifecycle state.

### 3. Per-hand recovery cooldown

`RECOVERING` no longer forces YOLO on every frame. Detection cadence is:

- no tracked hands: discovery on every frame, preserving quick startup;
- exactly one visible tracked hand or any recovering/absent second hand: once
  per `search_interval` (default 10 frames);
- two visible tracked hands: once per `verify_interval` (default 30 frames).

An invalid recovery attempt stays `RECOVERING` but waits until the next search
slot. A valid stereo seed returns only that hand to `TRACKING`. The other hand's
pose, history, and cadence are not reset.

This removes the current 208/300-frame detector hot loop. It intentionally does
not introduce asynchronous inference in this change; the goal is to remove
avoidable YOLO calls before considering a more complex worker-thread design.

## Data Flow

1. The coordinator decides whether this is a YOLO frame using visible hand
   count plus per-hand lifecycle and cadence.
2. YOLO runs once for the stereo batch.
3. Stereo pairs are created, then assigned through the persistent identity
   rules above.
4. Only absent/recovering identities may create new crop-camera seeds.
5. UmeTrack executes exactly once for the frame, merging previous-pose crops
   with accepted seed crops.
6. Projected landmarks and current OBBs are evaluated per hand.
7. A coherent display map is produced separately from internally retained
   grace-period poses.
8. Overlay and JSON consume the same display map, so ROI color, landmark color,
   hand ID, and lifecycle cannot diverge.

## Error and Recovery Rules

- Malformed/nonfinite detections, projections, calibration, depth, or crop
  cameras remain hard validation errors.
- A valid structure with low IoU, excessive center distance, or no matching
  OBB is a per-hand quality failure, not a process crash.
- One hand's failure never deletes or recolors the other hand.
- A missing association hides that hand immediately but purges internal state
  only after the configured anomaly threshold.
- Reset (`R`) clears both display and internal ownership for both hands.

## Test Plan

Unit and integration tests must cover:

- one visible hand never renders landmarks for the missing identity;
- a right-hand stereo pair cannot be drawn with green/hand-0 landmarks;
- a left-hand stereo pair cannot be drawn with pink/hand-1 landmarks;
- a brief one-frame detector miss hides the hand but retains internal grace;
- reaching the anomaly threshold removes only the failed pose and tracker
  history;
- a valid sibling hand remains stable while the other disappears or rejoins;
- stereo class disagreement cannot initialize a new hand;
- temporal continuity preserves identity during a close crossing when class
  evidence is not consistently opposite;
- recovery observes the default 10-frame cooldown instead of YOLO every frame;
- two stable hands retain the default 30-frame verification cadence;
- overlay and JSON use the same displayable hand set;
- existing replay, realtime, one-hand, two-hand, calibration, and malformed
  input tests remain green.

## Live Acceptance

Run the native realtime entrypoint for at least 300 frames and deliberately:

1. show only the left hand;
2. remove it and show only the right hand;
3. show both hands;
4. remove and reintroduce either hand.

Acceptance requires:

- no landmark set for a hand that is not currently associated/displayable;
- ROI and landmarks retain the same left/right color and hand ID;
- the remaining hand does not reset when its sibling disappears;
- both hands can independently rejoin;
- no process exception;
- detector-frame rate follows the configured cadence instead of remaining in a
  recovery hot loop;
- the capture and preview close cleanly after the bounded run.

