# Adaptive Crossing Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep the normal 30-frame YOLO verification cadence, but make an explicit per-hand UmeTrack pose anomaly request one YOLO attempt on the next processed frame and allow a strictly validated early stereo seed to restore that hand without waiting for three watchdog failures.

**Architecture:** Add a pure pose-health measurement beside the existing YOLO watchdog metrics, then extend `ReplayRuntime` with per-hand suspect and one-shot force state. `process_frame` preflights health, association, seed, and watchdog decisions before committing state; it excludes only the suspect hand's stale wrist from bootstrap identity context, preserves the healthy sibling, and records the forced-recovery path in JSON diagnostics. The existing coordinator cadence, stereo geometry, identity thresholds, and three-anomaly fallback remain unchanged.

**Tech Stack:** Python 3.9, NumPy, OpenCV, Ultralytics YOLO OBB adapter, UmeTrack, stdlib `unittest`.

---

## Scope and invariants

- Default `search_interval=10`, `verify_interval=30`, and `max_anomalies=3` do not change.
- YOLO remains the only discovery/recovery detector; do not add MediaPipe/Palm.
- A force is one-shot: it is consumed when the next detector attempt starts and is not recreated while the hand remains suspect.
- Pose-health conditions are per-hand: missing tracker output, outside ratio `> 0.50` in either view, or wrist jump `> 150 mm`.
- Exact-boundary values (`0.50`, `150 mm`) are healthy; malformed/non-finite payloads raise `ValueError`.
- Overlap between hands is not a health signal.
- Early recovery still requires both stereo views and the existing association/crop/watchdog gates.
- The healthy sibling is never reset, hidden, relabeled, or removed from bootstrap temporal context.
- All fallible decisions are preflighted before coordinator/display/pose/diagnostic mutation, except a deliberately hand-scoped tracker-history reset needed immediately before early seeded inference.

## File structure

- Modify `lib/realtime/yolo_state.py`: add immutable pose-health measurement and pure evaluator.
- Modify `run_yolo_obb_umetrack_replay.py`: add suspect/force state, one-shot scheduling, early-seed eligibility, atomic commit, and diagnostics.
- Modify `run_yolo_obb_umetrack_realtime.py`: clear the new state on `R` reset.
- Modify `tests/test_yolo_obb_pipeline.py`: unit-test health metrics and unchanged coordinator cadence.
- Modify `tests/test_yolo_obb_replay.py`: forced scheduling, early seed, fallback, sibling isolation, atomicity, and JSON tests.
- Modify `tests/test_yolo_obb_realtime.py`: manual reset regression.
- Update `README.md`: describe event-driven recovery while documenting that steady two-hand verification stays at 30 frames.

### Task 1: Add a strict pure pose-health evaluator

**Files:**
- Modify: `lib/realtime/yolo_state.py`
- Test: `tests/test_yolo_obb_pipeline.py`

- [ ] **Step 1: Write failing measurement and evaluator tests**

Add a `PoseHealthTests` group. Use two 21-point projections so the tests exercise the exact two-view contract:

```python
class PoseHealthTests(unittest.TestCase):
    def projected(self, outside_count=0):
        points = np.tile(np.array([[50.0, 50.0]]), (21, 1))
        points[:outside_count] = (-1.0, 50.0)
        return {0: {"points": points.copy()}, 1: {"points": points.copy()}}

    def test_healthy_pose_is_json_native_and_immutable(self):
        measurement = evaluate_pose_health(
            self.projected(),
            image_size={0: (848, 800), 1: (848, 800)},
            previous_wrist_mm=(0, 0, 500),
            current_wrist_mm=(20, 0, 500),
        )
        self.assertTrue(measurement.valid)
        self.assertEqual(measurement.reason, "ok")
        self.assertEqual(measurement.maximum_outside_ratio, 0.0)
        json.dumps(measurement.to_jsonable(), allow_nan=False)
        with self.assertRaises(TypeError):
            measurement.per_view_outside_ratio[0] = 1.0

    def test_more_than_half_outside_either_view_is_suspect(self):
        projected = self.projected()
        projected[1] = self.projected(outside_count=11)[1]
        measurement = evaluate_pose_health(
            projected, image_size={0: (848, 800), 1: (848, 800)}
        )
        self.assertFalse(measurement.valid)
        self.assertEqual(measurement.reason, "outside_ratio_above_threshold")

    def test_exact_half_outside_is_not_suspect(self):
        points = np.tile(np.array([[50.0, 50.0]]), (20, 1))
        points[:10] = (-1.0, 50.0)
        projected = {0: {"points": points}, 1: {"points": points.copy()}}
        self.assertTrue(evaluate_pose_health(
            projected, image_size={0: (848, 800), 1: (848, 800)}
        ).valid)

    def test_wrist_jump_above_150mm_is_suspect_but_boundary_is_valid(self):
        args = dict(projected_points_by_view=self.projected(),
                    image_size={0: (848, 800), 1: (848, 800)},
                    previous_wrist_mm=(0, 0, 500))
        self.assertTrue(evaluate_pose_health(
            current_wrist_mm=(150, 0, 500), **args
        ).valid)
        self.assertEqual(evaluate_pose_health(
            current_wrist_mm=(151, 0, 500), **args
        ).reason, "wrist_jump_above_threshold")

    def test_pose_health_rejects_malformed_payloads(self):
        bad_cases = [
            ({0: {"points": [[1, 2]]}}, {0: (848, 800)}),
            ({0: {"points": [[np.nan, 2]]}, 1: {"points": [[1, 2]]}},
             {0: (848, 800), 1: (848, 800)}),
        ]
        for projected, sizes in bad_cases:
            with self.subTest(projected=projected):
                with self.assertRaises(ValueError):
                    evaluate_pose_health(projected, image_size=sizes)
```

Also add a regression showing the existing coordinator still schedules two stable hands at frames `[0, 30, 60]`; do not add hand overlap to the evaluator API.

- [ ] **Step 2: Run the focused pipeline suite and confirm RED**

```bash
cd /private/tmp/UmeTrack-main-live-20260819
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
```

Expected: import failures for `PoseHealthMeasurement` / `evaluate_pose_health`.

- [ ] **Step 3: Implement the immutable measurement contract**

Add next to `WatchdogMeasurement`:

```python
@dataclass(frozen=True)
class PoseHealthMeasurement:
    valid: bool
    reason: str
    maximum_outside_ratio: float
    wrist_jump_mm: float | None
    per_view_outside_ratio: Mapping[Any, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.valid, bool) or not isinstance(self.reason, str):
            raise ValueError("valid and reason have invalid types")
        if self.valid and self.reason != "ok":
            raise ValueError("valid measurements must have reason 'ok'")
        if not self.valid and (not self.reason or self.reason == "ok"):
            raise ValueError("invalid measurements require a failure reason")
        ratios = self.per_view_outside_ratio
        if not isinstance(ratios, Mapping) or set(ratios) != {0, 1}:
            raise ValueError("per_view_outside_ratio must contain exact views 0 and 1")
        copied: dict[int, float] = {}
        for key, value in ratios.items():
            if not _view_key_valid(key) or isinstance(value, bool):
                raise ValueError("outside ratios must use exact views and numeric values")
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ValueError("outside ratios must be finite in [0, 1]")
            copied[int(key)] = number
        maximum = float(self.maximum_outside_ratio)
        if not math.isfinite(maximum) or not 0.0 <= maximum <= 1.0:
            raise ValueError("maximum_outside_ratio must be finite in [0, 1]")
        if maximum != max(copied.values()):
            raise ValueError("maximum_outside_ratio must match the per-view maximum")
        jump = self.wrist_jump_mm
        if jump is not None:
            jump = float(jump)
            if not math.isfinite(jump) or jump < 0:
                raise ValueError("wrist_jump_mm must be finite and nonnegative")
        object.__setattr__(self, "maximum_outside_ratio", maximum)
        object.__setattr__(self, "wrist_jump_mm", jump)
        object.__setattr__(self, "per_view_outside_ratio", MappingProxyType(copied))

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reason": self.reason,
            "maximum_outside_ratio": self.maximum_outside_ratio,
            "wrist_jump_mm": self.wrist_jump_mm,
            "per_view_outside_ratio": dict(self.per_view_outside_ratio),
        }
```

- [ ] **Step 4: Implement the evaluator with strict two-view validation**

Reuse `projection_outside_ratio` and `wrist_jump`:

```python
def evaluate_pose_health(
    projected_points_by_view: Mapping[Any, Any],
    *,
    image_size: Mapping[Any, Sequence[float]],
    previous_wrist_mm: Any = None,
    current_wrist_mm: Any = None,
    outside_ratio_threshold: float = 0.50,
    wrist_jump_threshold_mm: float = 150.0,
) -> PoseHealthMeasurement:
    if not isinstance(projected_points_by_view, Mapping) or set(projected_points_by_view) != {0, 1}:
        raise ValueError("projected_points_by_view must contain exact views 0 and 1")
    if not isinstance(image_size, Mapping) or set(image_size) != {0, 1}:
        raise ValueError("image_size must contain exact views 0 and 1")
    for name, value, upper in (
        ("outside_ratio_threshold", outside_ratio_threshold, 1.0),
        ("wrist_jump_threshold_mm", wrist_jump_threshold_mm, None),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric")
        if not math.isfinite(value) or value < 0 or (upper is not None and value > upper):
            raise ValueError(f"{name} is out of range")
    if (previous_wrist_mm is None) != (current_wrist_mm is None):
        raise ValueError("both wrist points must be supplied together")

    ratios: dict[int, float] = {}
    for view in (0, 1):
        value = projected_points_by_view[view]
        visible = None
        if isinstance(value, Mapping):
            visible = value.get("visible")
            value = value.get("points", value.get("projected"))
        if value is None:
            raise ValueError(f"projected[{view}] missing points")
        ratios[view] = projection_outside_ratio(value, image_size[view], visible)
    maximum = max(ratios.values())
    jump = None if previous_wrist_mm is None else wrist_jump(previous_wrist_mm, current_wrist_mm)
    if maximum > outside_ratio_threshold:
        reason = "outside_ratio_above_threshold"
    elif jump is not None and jump > wrist_jump_threshold_mm:
        reason = "wrist_jump_above_threshold"
    else:
        reason = "ok"
    return PoseHealthMeasurement(reason == "ok", reason, maximum, jump, ratios)
```

- [ ] **Step 5: Run the focused suite and commit**

Run the Step 2 command. Expected: all pipeline tests pass.

```bash
git add lib/realtime/yolo_state.py tests/test_yolo_obb_pipeline.py
git commit -m "Add per-hand pose health checks"
```

### Task 2: Add one-shot forced detection without changing normal cadence

**Files:**
- Modify: `run_yolo_obb_umetrack_replay.py`
- Test: `tests/test_yolo_obb_replay.py`

- [ ] **Step 1: Write failing scheduling and per-hand health tests**

Add deterministic replay tests using the existing fake detector/coordinator/tracker helpers:

```python
def test_pose_anomaly_forces_exactly_the_next_frame_then_returns_to_cadence(self):
    runtime = self.runtime_for_two_tracked_hands()
    runtime.coordinator.verify_interval = 30
    runtime.pose_health_fn = lambda hand, *_: (
        PoseHealthMeasurement(False, "wrist_jump_above_threshold", 0.0, 151.0,
                              {0: 0.0, 1: 0.0})
        if hand == 0 else
        PoseHealthMeasurement(True, "ok", 0.0, 1.0, {0: 0.0, 1: 0.0})
    )
    first = process_frame(runtime, 1, self.frame())
    self.assertFalse(first.detection_ran)
    self.assertEqual(runtime.force_detect_hands, {0})

    runtime.detector.outputs = [[], []]
    second = process_frame(runtime, 2, self.frame())
    self.assertTrue(second.detection_ran)
    self.assertEqual(second.diagnostics["forced_detection_hands"], [0])
    self.assertEqual(runtime.force_detect_hands, set())

    third = process_frame(runtime, 3, self.frame())
    self.assertFalse(third.detection_ran)

def test_missing_tracker_hand_forces_only_that_hand(self):
    runtime = self.runtime_for_two_tracked_hands()
    runtime.tracker.outputs = [{1: self.pose(1)}]
    process_frame(runtime, 1, self.frame())
    self.assertEqual(runtime.suspect_hands, {0})
    self.assertEqual(runtime.force_detect_hands, {0})
    self.assertIn(1, runtime.displayable_hands)

def test_overlap_does_not_force_detection(self):
    runtime = self.runtime_for_two_tracked_hands()
    # Deliberately overlapping detector geometry is irrelevant on a
    # tracking-only healthy frame.
    runtime.pose_health_fn = lambda hand, *_: PoseHealthMeasurement(
        True, "ok", 0.0, 0.0, {0: 0.0, 1: 0.0}
    )
    process_frame(runtime, 1, self.frame())
    self.assertEqual(runtime.force_detect_hands, set())
    self.assertEqual(runtime.detector.calls, 0)
```

Add cases for both outside-ratio and wrist-jump triggers, exact thresholds, and one suspect hand with the sibling still visible. Assert normal two-hand frames 1–29 do not run YOLO and frame 30 does.

- [ ] **Step 2: Run replay tests and confirm RED**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_replay.py'
```

Expected: `ReplayRuntime` lacks the new state/callback and diagnostics.

- [ ] **Step 3: Add runtime fields and strict wrist extraction**

Import `PoseHealthMeasurement` and `evaluate_pose_health`, then extend the dataclass:

```python
@dataclass
class ReplayRuntime:
    # existing fields unchanged
    suspect_hands: set[int] = field(default_factory=set)
    force_detect_hands: set[int] = field(default_factory=set)
    pose_health_reasons: dict[int, str] = field(default_factory=dict)
    early_seed_status: dict[int, str] = field(default_factory=dict)
    pose_health_fn: Callable[[int, Any, Any, Any], PoseHealthMeasurement] | None = None
```

Add a helper that reads the UmeTrack wrist translation without accepting a malformed pose:

```python
def _wrist_point_mm(pose: Any) -> np.ndarray:
    wrist_xform = getattr(pose, "wrist_xform", None)
    if wrist_xform is not None:
        transform = np.asarray(wrist_xform, dtype=float)
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError("wrist_xform must have finite shape (4, 4)")
        point = transform[:3, 3].copy()
    else:
        landmarks = np.asarray(getattr(pose, "landmarks", None), dtype=float)
        if landmarks.shape != (21, 3) or not np.all(np.isfinite(landmarks)):
            raise ValueError("pose must provide finite wrist_xform or (21, 3) landmarks")
        point = landmarks[0].copy()
    point.setflags(write=False)
    return point
```

Do not silently synthesize a zero wrist.

- [ ] **Step 4: Preflight health before committing state**

Add a pure helper called after current `poses` and local `projection_observations` are built:

```python
def _preflight_pose_health(runtime, previous, poses, observations, stereo_frame):
    sizes = {0: (stereo_frame.left.shape[1], stereo_frame.left.shape[0]),
             1: (stereo_frame.right.shape[1], stereo_frame.right.shape[0])}
    decisions = {}
    for hand in sorted(set(previous) & set(poses)):
        observation = observations.get(hand)
        if observation is None or set(observation.get("projected", {})) != {0, 1}:
            raise ValueError(f"hand {hand} missing pose-health projections")
        if runtime.pose_health_fn is None:
            measurement = evaluate_pose_health(
                observation["projected"], image_size=sizes,
                previous_wrist_mm=_wrist_point_mm(previous[hand]),
                current_wrist_mm=_wrist_point_mm(poses[hand]),
            )
        else:
            measurement = runtime.pose_health_fn(
                hand, previous[hand], poses[hand], observation
            )
        if not isinstance(measurement, PoseHealthMeasurement):
            raise ValueError("pose_health_fn must return PoseHealthMeasurement")
        decisions[hand] = measurement
    for hand in sorted(set(previous) - set(poses)):
        decisions[hand] = PoseHealthMeasurement(
            False, "tracker_output_missing", 0.0, None, {0: 0.0, 1: 0.0}
        )
    return decisions
```

Important ordering: calculate and validate this map locally before changing `displayable_hands`, coordinator state, `previous_poses`, `projection_observations`, or force/suspect sets.

- [ ] **Step 5: Consume current forces and arm only healthy-to-suspect transitions**

At the beginning of `process_frame`:

```python
forced_detection_hands = set(runtime.force_detect_hands)
run_yolo = bool(forced_detection_hands) or bool(
    runtime.coordinator.should_detect(frame_index, tracked_ids)
)
```

Do not clear the runtime set yet. After every association/seed/watchdog/health preflight succeeds, commit:

```python
if run_yolo:
    runtime.force_detect_hands.difference_update(forced_detection_hands)

for hand, measurement in pose_health.items():
    runtime.pose_health_reasons[hand] = measurement.reason
    if measurement.valid:
        continue
    runtime.displayable_hands.discard(hand)
    if hand not in runtime.suspect_hands:
        runtime.suspect_hands.add(hand)
        if not run_yolo:
            runtime.force_detect_hands.add(hand)
```

If an anomaly is first discovered during a frame where YOLO already ran, that detector attempt is not retroactively considered forced. Keep the hand suspect and let existing watchdog/seed handling decide it; only arm the next-frame force if no valid current association/candidate resolved the anomaly.

The missing-output path must not immediately destroy the sibling. Preserve the existing hand-scoped lost/reset behavior, but record the missing hand's force request before its internal pose is removed.

- [ ] **Step 6: Add temporary diagnostics and confirm GREEN**

Add at least:

```python
"forced_detection_hands": sorted(forced_detection_hands),
"pose_health": {
    str(hand): measurement.to_jsonable()
    for hand, measurement in pose_health.items()
},
```

Run the Step 2 command. Expected: all replay tests pass, forced detection occurs exactly once, and stable two-hand verification remains frame 30 based.

- [ ] **Step 7: Commit forced scheduling**

```bash
git add run_yolo_obb_umetrack_replay.py tests/test_yolo_obb_replay.py
git commit -m "Force YOLO after pose health anomalies"
```

### Task 3: Allow a suspect hand to use a strict early stereo seed

**Files:**
- Modify: `run_yolo_obb_umetrack_replay.py`
- Test: `tests/test_yolo_obb_replay.py`

- [ ] **Step 1: Write failing early-recovery tests**

Add tests for four paths:

```python
def test_valid_suspect_seed_recovers_before_three_anomalies(self):
    runtime = self.runtime_for_two_tracked_hands()
    runtime.suspect_hands = {0}
    runtime.force_detect_hands = {0}
    runtime.coordinator.anomaly_streaks[0] = 1
    runtime.bootstrap.seeds = {0: self.seed(hand=0)}
    runtime.tracker.outputs = [{0: self.pose(0), 1: self.pose(1)}]
    with patch("run_yolo_obb_umetrack_replay.evaluate_watchdog",
               return_value=self.valid_watchdog()):
        result = process_frame(runtime, 2, self.frame())
    self.assertEqual(set(result.tracked_hands), {0, 1})
    self.assertNotIn(0, runtime.suspect_hands)
    self.assertEqual(runtime.coordinator.anomaly_streaks[0], 0)
    self.assertEqual(runtime.tracker.track_calls, 1)
    self.assertNotIn(1, runtime.tracker.reset_hands)

def test_bootstrap_excludes_only_suspect_stale_pose(self):
    runtime = self.runtime_for_two_tracked_hands()
    runtime.suspect_hands = {0}
    runtime.force_detect_hands = {0}
    process_frame(runtime, 2, self.frame())
    self.assertEqual(set(runtime.bootstrap.previous_seen), {1})

def test_no_early_candidate_keeps_grace_and_does_not_hot_loop(self):
    runtime = self.runtime_for_two_tracked_hands()
    runtime.suspect_hands = {0}
    runtime.force_detect_hands = {0}
    runtime.bootstrap.seeds = {}
    first = process_frame(runtime, 2, self.frame())
    self.assertIn(0, runtime.previous_poses)
    self.assertEqual(first.diagnostics["early_seed_status"]["0"], "unavailable")
    self.assertFalse(process_frame(runtime, 3, self.frame()).detection_ran)

def test_rejected_early_seed_resets_only_suspect_hand(self):
    runtime = self.runtime_for_two_tracked_hands()
    runtime.suspect_hands = {0}
    runtime.force_detect_hands = {0}
    runtime.bootstrap.seeds = {0: self.seed(hand=0)}
    with patch("run_yolo_obb_umetrack_replay.evaluate_watchdog",
               return_value=self.invalid_watchdog("iou_below_threshold")):
        result = process_frame(runtime, 2, self.frame())
    self.assertNotIn(0, result.tracked_hands)
    self.assertIn(1, result.tracked_hands)
    self.assertEqual(runtime.tracker.reset_hands, [0])
    self.assertEqual(runtime.coordinator.get_state(0), HandLifecycle.RECOVERING)
    self.assertEqual(runtime.coordinator.get_state(1), HandLifecycle.TRACKING)
```

Also add a no-sibling-theft case where a suspect hand 0 candidate has hand-1 ownership or lacks either stereo view; expect rejection/error before state mutation. Snapshot coordinator states/streaks, display state, previous poses, force/suspect sets, and reset calls in the malformed case.

- [ ] **Step 2: Run replay tests and confirm RED**

Run the Task 2 Step 2 command.

Expected: suspect hand is not in `seedable_hands`, so the candidate is discarded; bootstrap still sees the stale wrist.

- [ ] **Step 3: Exclude the suspect wrist but retain healthy siblings**

Replace the bootstrap call's temporal context only; keep the complete `previous` map for UmeTrack continuity:

```python
bootstrap_previous = {
    hand: pose for hand, pose in previous.items()
    if hand not in runtime.suspect_hands
}
raw_seeds = runtime.bootstrap.seed(input_frame, detections, bootstrap_previous)
```

Tests must assert exact identity context `{1}` when hand 0 is suspect and `{0}` when hand 1 is suspect.

- [ ] **Step 4: Extend seed eligibility without changing coordinator lifecycle rules**

Do not change `YoloTrackingCoordinator.seedable_hands()`. In `process_frame`, calculate:

```python
lifecycle_seedable = {
    hand for hand in runtime.coordinator.seedable_hands()
    if str(runtime.coordinator.get_state(hand)).lower() in (
        "absent", "recovering",
        "handlifecycle.absent", "handlifecycle.recovering",
    )
}
early_seedable = set(runtime.suspect_hands) if run_yolo else set()
allowed = lifecycle_seedable | early_seedable
```

Each `raw_seed` must still pass `_validate_seed_payload`. A seed is an early candidate only when its hand is in `early_seedable` but not `lifecycle_seedable`.

- [ ] **Step 5: Reset only an attempted early hand and perform one track call**

Before `track_frame_with_seed_crops`, after every raw seed and association input is structurally preflighted:

```python
early_attempts = set(seeds) & early_seedable
if early_attempts and hasattr(runtime.tracker, "reset_history"):
    runtime.tracker.reset_history(sorted(early_attempts))
```

Call `track_frame_with_seed_crops` exactly once with the complete `previous` map and merged seeds. Track `early_reset_hands` so a rejected result is not reset twice later.

For every seeded output retain the existing strict checks:

- projection observation exists;
- accepted OBB association has exact views `{0, 1}`;
- depth consistency is finite and within `runtime.max_depth_consistency_mm`;
- `evaluate_watchdog(...).valid` is true.

- [ ] **Step 6: Commit the early candidate outcome atomically**

Build `seed_decisions` and `early_status` locally first. Then use this outcome table:

```python
for hand in sorted(early_attempts):
    decision = seed_decisions[hand]
    if decision["valid"]:
        runtime.coordinator.observe(hand, True, "ok")
        runtime.coordinator.accept_seed(hand)
        runtime.displayable_hands.add(hand)
        runtime.suspect_hands.discard(hand)
        runtime.force_detect_hands.discard(hand)
        runtime.pose_health_reasons[hand] = "ok"
        early_status[hand] = "accepted"
    else:
        runtime.coordinator.observe(hand, False, decision["reason"])
        runtime.coordinator.mark_recovering(hand)
        poses.pop(hand, None)
        runtime.displayable_hands.discard(hand)
        runtime.force_detect_hands.discard(hand)
        if hand not in early_reset_hands:
            runtime.tracker.reset_history([hand])
        early_status[hand] = "rejected"
```

For a suspect hand with no seed set `early_status[hand] = "unavailable"`; retain its internal grace pose and do not call `reset_history`. Do not re-arm an immediate force. The existing watchdog observation path continues toward the original three-anomaly fallback.

- [ ] **Step 7: Run tests and commit**

Run the replay suite. Expected: all paths pass, the valid candidate restores before anomaly streak 3, the unavailable path does not hot-loop, and sibling state is identical before/after suspect recovery.

```bash
git add run_yolo_obb_umetrack_replay.py tests/test_yolo_obb_replay.py
git commit -m "Recover suspect hands with early stereo seeds"
```

### Task 4: Finalize diagnostics and realtime reset semantics

**Files:**
- Modify: `run_yolo_obb_umetrack_replay.py`
- Modify: `run_yolo_obb_umetrack_realtime.py`
- Test: `tests/test_yolo_obb_replay.py`
- Test: `tests/test_yolo_obb_realtime.py`

- [ ] **Step 1: Write failing JSON and reset tests**

In replay tests assert a forced frame record contains stable JSON-native values for both hands:

```python
payload = result.to_jsonable()
self.assertEqual(payload["diagnostics"]["forced_detection_hands"], [0])
self.assertEqual(payload["diagnostics"]["early_seed_status"]["0"], "accepted")
self.assertEqual(payload["diagnostics"]["hands"]["0"]["pose_health_reason"], "ok")
self.assertEqual(payload["diagnostics"]["hands"]["0"]["lifecycle"], "tracking")
self.assertEqual(payload["diagnostics"]["hands"]["0"]["anomaly_streak"], 0)
json.dumps(payload, allow_nan=False)
```

In realtime tests pre-populate all four new containers, press `R`, and assert they are empty after the existing hand 0/1 history reset and coordinator `mark_absent` calls.

- [ ] **Step 2: Run focused replay and realtime suites and confirm RED**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_replay.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_realtime.py'
```

Expected: missing diagnostics and reset assertions fail.

- [ ] **Step 3: Emit stable per-frame diagnostics**

At final `FrameResult` construction, emit:

```python
"forced_detection_hands": sorted(forced_detection_hands),
"early_seed_status": {
    str(hand): early_status.get(hand, "not_attempted") for hand in (0, 1)
},
"hands": {
    str(hand): {
        "tracked": hand in display_poses,
        "landmarks": (
            projection_observations[hand]["landmarks"].tolist()
            if hand in display_poses and hand in projection_observations else None
        ),
        "raw": (
            projection_observations[hand]["projected"]
            if hand in display_poses and hand in projection_observations else None
        ),
        "decision": decisions.get(hand),
        "pose_health_reason": runtime.pose_health_reasons.get(hand, "not_evaluated"),
        "lifecycle": str(runtime.coordinator.get_state(hand).value),
        "anomaly_streak": int(runtime.coordinator.anomaly_streaks[hand]),
        "suspect": hand in runtime.suspect_hands,
    }
    for hand in (0, 1)
},
```

Assign `runtime.early_seed_status = dict(early_status)` only in the final commit
phase, after every fallible validation has succeeded. Do not duplicate NumPy
arrays outside the existing `_jsonable` record boundary. Both hand keys must
always be present.

- [ ] **Step 4: Clear new state on manual reset**

In the existing `R` branch of `run_capture_loop`, after clearing previous/display/projection state:

```python
runtime.suspect_hands.clear()
runtime.force_detect_hands.clear()
runtime.pose_health_reasons.clear()
runtime.early_seed_status.clear()
```

Keep the current hand-scoped tracker resets and `mark_absent(0/1)` calls.

- [ ] **Step 5: Run focused tests and commit**

Run both Step 2 commands. Expected: replay and realtime suites pass and JSON serialization succeeds with `allow_nan=False`.

```bash
git add run_yolo_obb_umetrack_replay.py run_yolo_obb_umetrack_realtime.py \
  tests/test_yolo_obb_replay.py tests/test_yolo_obb_realtime.py
git commit -m "Expose adaptive recovery diagnostics"
```

### Task 5: Document, regression-test, and perform a bounded hardware acceptance run

**Files:**
- Modify: `README.md`
- Verify: all changed modules and all tests

- [ ] **Step 1: Document the behavior without changing defaults**

In the realtime YOLO section add:

```markdown
Stable two-hand tracking still uses `--verify-interval 30`. A per-hand pose-health
anomaly (missing tracker output, more than 50% projected landmarks outside either
view, or a wrist jump above 150 mm) requests one YOLO attempt on the next processed
frame. A valid two-view candidate can restore only that hand early; otherwise the
existing three-anomaly recovery path remains active. The healthy sibling is not reset.
```

Retain the existing model/confidence command and do not claim latency targets until the live acceptance run supplies evidence.

- [ ] **Step 2: Run all focused suites**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_replay.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_realtime.py'
```

Expected: all three suites report `OK`.

- [ ] **Step 3: Run the full automated gate**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_*.py'
conda run -n umetrack python -m py_compile \
  lib/realtime/yolo_state.py \
  run_yolo_obb_umetrack_replay.py \
  run_yolo_obb_umetrack_realtime.py \
  tests/test_yolo_obb_pipeline.py \
  tests/test_yolo_obb_replay.py \
  tests/test_yolo_obb_realtime.py
git diff --check
```

Expected: the full suite passes (baseline before this feature is 227 tests), compilation exits 0, and `git diff --check` prints nothing.

- [ ] **Step 4: Commit documentation and verification state**

```bash
git add README.md
git commit -m "Document adaptive crossing recovery"
```

- [ ] **Step 5: Run a bounded live T265 crossing acceptance test**

Only after automated tests pass and the Viewer/other capture processes are closed:

```bash
cd /private/tmp/UmeTrack-main-live-20260819
env MPLCONFIGDIR=/private/tmp/umetrack-mpl \
    XDG_CACHE_HOME=/private/tmp/umetrack-cache \
    conda run -n umetrack python run_yolo_obb_umetrack_realtime.py \
      --calibration /Users/nishiyi/Documents/FYP/T265-dataset/t265_calibration.json \
      --yolo-model /Users/nishiyi/Documents/FYP/best_v4.pt \
      --preview --json-output --verify-interval 30 --search-interval 10 \
      --max-frames 600 \
      > /private/tmp/t265_adaptive_crossing.jsonl
```

Expected acceptance evidence:

- calibration/model load and T265 native `848x800` capture succeed;
- JSON includes at least one `forced_detection_hands` event during a deliberate crossing;
- the forced event's detector frame is the immediately following processed frame;
- when an accepted candidate exists, `early_seed_status` becomes `accepted` and the same hand returns without waiting for anomaly streak 3;
- the sibling stays tracked and its reset count does not change;
- no repeated forced YOLO occurs on every frame while the same hand remains suspect;
- `verify_interval` in the command remains 30.

If the hardware run has no natural anomaly, report it as an inconclusive recovery acceptance rather than a pass; do not manufacture a success claim.

## Final review checklist

- [ ] Compare implementation against `docs/superpowers/specs/2026-08-21-adaptive-crossing-recovery-design.md` section by section.
- [ ] Confirm no default interval, YOLO threshold/model, stereo association threshold, crop margin, or capture behavior changed.
- [ ] Confirm every set/mapping hand key rejects bool/string/fractional IDs at public boundaries.
- [ ] Confirm every forced/suspect mutation happens after decision preflight and only affects the intended hand.
- [ ] Confirm early seeded inference invokes `track_frame_with_seed_crops` exactly once per processed frame.
- [ ] Confirm no-candidate fallback retains the old three-anomaly behavior and does not create a detector hot loop.
- [ ] Confirm accepted associations, displayed landmarks, JSON hands, and owner colors all reference the same public hand set.
- [ ] Request an independent spec review and code-quality review before branch integration.
