# YOLO UmeTrack Identity and Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep YOLO ROIs and UmeTrack landmarks bound to one stable left/right identity, suppress stale ghost landmarks, and remove the recovery detector hot loop.

**Architecture:** Strengthen stereo-pair identity assignment at the geometry boundary, then keep internal grace-period poses separate from the public/displayable hand set in the replay runtime. Feed the same accepted per-hand OBB association to preview and JSON, and make recovery use the configured search cadence rather than running YOLO every frame.

**Tech Stack:** Python 3.9, NumPy, OpenCV, Ultralytics YOLO OBB adapter, UmeTrack, stdlib `unittest`.

---

## File Structure

- Modify `lib/realtime/yolo_bootstrap.py`: enforce stereo handedness consensus for new identities and prevent a consensus-opposite pair from stealing an established identity.
- Modify `lib/realtime/yolo_state.py`: schedule recovery using `search_interval`; retain independent per-hand anomaly state.
- Modify `run_yolo_obb_umetrack_replay.py`: separate internal poses from displayable hands, purge only a hand that reaches recovery, and expose accepted per-hand OBB associations.
- Modify `lib/realtime/overlay.py`: render accepted associations using the owner hand's style instead of a detached raw class hint.
- Modify `run_yolo_obb_umetrack_realtime.py`: preview only the coherent display set and accepted associations.
- Modify `tests/test_yolo_obb_pipeline.py`: identity and cadence unit regressions.
- Modify `tests/test_yolo_obb_replay.py`: ghost suppression, per-hand purge, join, diagnostics, and association regressions.
- Modify `tests/test_yolo_obb_realtime.py`: preview color/association and reset regressions.
- Update `README.md`: document stable colors, recovery cadence, and live acceptance command.

### Task 1: Lock Stereo Pairs to Stable Hand Identities

**Files:**
- Modify: `lib/realtime/yolo_bootstrap.py:420-490`
- Test: `tests/test_yolo_obb_pipeline.py`

- [ ] **Step 1: Write failing identity-assignment tests**

Add tests that build real `StereoObbPair` values and verify these rules:

```python
def test_new_identity_requires_same_hand_hint_in_both_views(self):
    disagreeing = self.stereo_pair(left_hint=0, right_hint=1, world=(0, 0, 500))
    self.assertEqual(assign_hand_identities((disagreeing,), {}), ())

def test_consensus_opposite_pair_cannot_steal_established_identity(self):
    right_pair = self.stereo_pair(left_hint=1, right_hint=1, world=(0, 0, 500))
    previous = {0: self.pose_at(0, 0, 500)}
    self.assertEqual(assign_hand_identities((right_pair,), previous)[0][0], 1)

def test_disagreeing_pair_can_verify_established_identity_by_continuity(self):
    pair = self.stereo_pair(left_hint=0, right_hint=1, world=(0, 0, 505))
    previous = {0: self.pose_at(0, 0, 500)}
    self.assertEqual(assign_hand_identities((pair,), previous)[0][0], 0)
```

- [ ] **Step 2: Run the focused tests and confirm RED**

Run:

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
```

Expected: the new-identity disagreement and opposite-consensus tests fail because class hints are currently only a soft cost.

- [ ] **Step 3: Add an explicit consensus helper and feasibility gate**

Add beside `_class_assignment_penalty`:

```python
def _consensus_hand_hint(pair: StereoObbPair) -> Optional[int]:
    return pair.left.hand_hint if pair.left.hand_hint == pair.right.hand_hint else None


def _identity_feasible(pair: StereoObbPair, hand_index: int, established: bool) -> bool:
    consensus = _consensus_hand_hint(pair)
    if consensus is not None:
        return consensus == hand_index
    return established
```

In the `assign_hand_identities` feasibility loop, reject an assignment before the temporal-distance check when:

```python
if not _identity_feasible(pair, hand_index, hand_index in previous):
    feasible = False
    break
```

Keep the existing cardinality, temporal distance, geometry cost, class penalty,
and deterministic index tie-break after this gate.

- [ ] **Step 4: Run focused tests and confirm GREEN**

Run the pipeline suite command from Step 2.

Expected: all pipeline tests pass, including the three new identity cases and existing crossing/tie cases.

- [ ] **Step 5: Commit identity ownership**

```bash
git add lib/realtime/yolo_bootstrap.py tests/test_yolo_obb_pipeline.py
git commit -m "Fix stereo hand identity ownership"
```

### Task 2: Separate Internal Pose Grace from Displayable Hands

**Files:**
- Modify: `run_yolo_obb_umetrack_replay.py:50-105,210-330`
- Test: `tests/test_yolo_obb_replay.py`

- [ ] **Step 1: Write failing ghost and per-hand recovery tests**

Add regressions that drive `process_frame` with deterministic fakes:

```python
def test_missing_current_association_hides_pose_but_retains_internal_grace(self):
    runtime = self.runtime([{0: self.pose()}], {})
    runtime.previous_poses = {0: self.pose()}
    runtime.displayable_hands = {0}
    runtime.watchdog_fn = lambda _d, _o, _f: (False, "missing_projection_observations")
    with patch("run_yolo_obb_umetrack_replay._associate_current_obbs", return_value={}):
        result = process_frame(runtime, 0, self.frame())
    self.assertNotIn(0, result.tracked_hands)
    self.assertIn(0, runtime.previous_poses)
    self.assertNotIn(0, runtime.displayable_hands)

def test_third_invalid_observation_purges_only_failed_hand(self):
    runtime = self.runtime(
        [{0: self.pose(), 1: self.pose()} for _ in range(3)], {}
    )
    runtime.previous_poses = {0: self.pose(), 1: self.pose()}
    runtime.displayable_hands = {0, 1}
    runtime.coordinator.max_anomalies = 3
    # Return invalid for hand 0 and valid for hand 1 on every detector frame.
    for frame_index in range(3):
        process_frame(runtime, frame_index, self.frame())
    self.assertNotIn(0, runtime.previous_poses)
    self.assertIn(1, runtime.previous_poses)
    self.assertEqual(runtime.tracker.reset_calls, [[0]])
```

Also assert that `FrameResult.to_jsonable()["tracked_hands"]` and preview input
exclude a hidden hand while diagnostics retain its invalid reason.

- [ ] **Step 2: Run replay tests and confirm RED**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_replay.py'
```

Expected: construction fails because `displayable_hands` and accepted association output do not exist, or the ghost hand remains in `FrameResult.tracked_hands`.

- [ ] **Step 3: Add explicit display and association state**

Extend the dataclasses:

```python
@dataclass
class FrameResult:
    # existing fields remain
    associated_obbs: dict[int, Any] = field(default_factory=dict)


@dataclass
class ReplayRuntime:
    # existing fields remain
    displayable_hands: set[int] = field(default_factory=set)
```

At the beginning of `process_frame`, schedule from `runtime.displayable_hands`
rather than every internally retained pose. After tracking and current OBB
association:

```python
displayable = set(runtime.displayable_hands)

if run_yolo:
    for hand in poses:
        valid, reason = runtime.watchdog_fn(
            detections, runtime.projection_observations.get(hand), stereo_frame
        )
        newly_recovering = runtime.coordinator.observe(
            hand, bool(valid), "ok" if valid else str(reason)
        )
        if valid:
            displayable.add(hand)
        else:
            displayable.discard(hand)
        for failed in newly_recovering:
            poses.pop(failed, None)
            displayable.discard(failed)
            runtime.projection_observations.pop(failed, None)
            runtime.tracker.reset_history([failed])

runtime.previous_poses = poses
runtime.displayable_hands = displayable & set(poses)
display_poses = {hand: poses[hand] for hand in sorted(runtime.displayable_hands)}
```

Use `display_poses` for `FrameResult.tracked_hands`, landmark diagnostics, and
public JSON. Use `poses` only for the next UmeTrack call. Store only accepted,
valid per-hand entries in `FrameResult.associated_obbs`; do not expose another
hand's raw association as the hidden hand's ROI.

Seed acceptance adds the seeded hand to `displayable_hands` only after its first
projection/watchdog decision is valid. Reset and lost-hand handling remove the
hand from both internal and display state.

- [ ] **Step 4: Run replay tests and confirm GREEN**

Run the replay suite command from Step 2.

Expected: all tests pass; the first miss hides only the failed display identity,
the third consecutive miss purges only its internal pose, and the valid sibling
continues.

- [ ] **Step 5: Commit display-state separation**

```bash
git add run_yolo_obb_umetrack_replay.py tests/test_yolo_obb_replay.py
git commit -m "Suppress stale UmeTrack hand displays"
```

### Task 3: Throttle Recovery Detection

**Files:**
- Modify: `lib/realtime/yolo_state.py:250-270`
- Test: `tests/test_yolo_obb_pipeline.py`

- [ ] **Step 1: Write the failing recovery-cadence test**

```python
def test_recovering_hand_uses_search_interval_when_sibling_is_visible(self):
    coordinator = YoloTrackingCoordinator(
        search_interval=10, verify_interval=30, max_anomalies=3
    )
    coordinator.mark_tracked(0)
    coordinator.mark_recovering(1)
    actual = [
        frame for frame in range(31)
        if coordinator.should_detect(frame, (0,))
    ]
    self.assertEqual(actual, [0, 10, 20, 30])
```

Retain existing tests that expect every-frame discovery for zero displayable
hands and frames `[0, 30, 60]` for two stable hands.

- [ ] **Step 2: Run pipeline tests and confirm RED**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
```

Expected: the new test receives every frame because any `RECOVERING` state
currently bypasses the configured cadence.

- [ ] **Step 3: Make cadence depend on visible hand count**

Replace the unconditional recovery branch in `should_detect` with:

```python
if not hands:
    return True
has_recovery = any(
    state is HandLifecycle.RECOVERING for state in self.states.values()
)
interval = self.search_interval if len(hands) == 1 or has_recovery else self.verify_interval
return frame_index % interval == 0
```

Do not add asynchronous inference, timers, sleeps, or global mutable state.

- [ ] **Step 4: Run pipeline and replay tests**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_replay.py'
```

Expected: both suites pass; recovering with a visible sibling runs on frames
0/10/20/30, zero-hand discovery remains every frame, and two-hand verification
remains 0/30/60.

- [ ] **Step 5: Commit cadence control**

```bash
git add lib/realtime/yolo_state.py tests/test_yolo_obb_pipeline.py tests/test_yolo_obb_replay.py
git commit -m "Throttle YOLO hand recovery cadence"
```

### Task 4: Render Only Accepted Per-Hand Associations

**Files:**
- Modify: `lib/realtime/overlay.py:65-125`
- Modify: `run_yolo_obb_umetrack_realtime.py:110-145`
- Test: `tests/test_yolo_obb_pipeline.py`
- Test: `tests/test_yolo_obb_realtime.py`

- [ ] **Step 1: Write failing association-color and preview tests**

Add an overlay test where the raw detection says hand 0 but the accepted owner
map says hand 1. The accepted owner must determine both style and label:

```python
def test_associated_obb_uses_owner_style_not_detached_raw_hint(self):
    detection = self.detection(view=0, hand_hint=0, corners=self.square())
    rendered = render_yolo_detections(
        [self.gray(), self.gray()],
        [[detection], []],
        detection_frame=True,
        associations={1: {0: detection}},
    )
    self.assertTrue(self.contains_color(rendered[0], HAND_STYLES[1].color))
    self.assertFalse(self.contains_color(rendered[0], HAND_STYLES[0].color))
```

Add realtime tests asserting `_preview` passes `result.associated_obbs`, and a
hidden hand in internal `runtime.previous_poses` is absent from the landmark set.

- [ ] **Step 2: Run overlay/realtime tests and confirm RED**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_realtime.py'
```

Expected: `render_yolo_detections` rejects the new `associations` argument or
uses the raw detection hint, and `_preview` does not forward accepted ownership.

- [ ] **Step 3: Extend overlay with an accepted-association path**

Add an optional keyword-only parameter:

```python
def render_yolo_detections(
    images,
    detections_by_view,
    *,
    detection_frame,
    states=None,
    roi_sources=None,
    associations=None,
):
```

When `associations` is provided, strictly validate exact hand IDs 0/1 and view
IDs 0/1, then draw only those detections. Choose `HAND_STYLES[hand]`, and label
with owner hand, confidence, state, and ROI source. Preserve the existing raw
detector rendering path for isolated detector diagnostics and existing callers.

In `_preview`, pass:

```python
associations=result.associated_obbs
```

Continue building landmarks only from `result.tracked_hands`. This guarantees
the landmark and OBB overlay consume the same public identity set.

- [ ] **Step 4: Run focused tests and confirm GREEN**

Run both commands from Step 2.

Expected: accepted owner color wins; hidden internal poses are not rendered;
existing grayscale/BGR immutability and malformed-input tests remain green.

- [ ] **Step 5: Commit coherent overlay ownership**

```bash
git add lib/realtime/overlay.py run_yolo_obb_umetrack_realtime.py tests/test_yolo_obb_pipeline.py tests/test_yolo_obb_realtime.py
git commit -m "Bind realtime overlays to accepted hands"
```

### Task 5: Documentation, Full Verification, and Live Acceptance

**Files:**
- Modify: `README.md`
- Test: `tests/test_yolo_obb_pipeline.py`
- Test: `tests/test_yolo_obb_replay.py`
- Test: `tests/test_yolo_obb_realtime.py`

- [ ] **Step 1: Document stable identities and cadence**

Add a short realtime note to `README.md`:

```markdown
In YOLO-OBB realtime mode, `L/0` is always green and `R/1` is always pink.
Only an accepted stereo association is drawn; an unmatched pose is retained
internally only for the anomaly grace period and is not displayed. With one
visible hand, recovery/search uses `--search-interval` (default 10); two stable
hands use `--verify-interval` (default 30).
```

- [ ] **Step 2: Run all focused suites**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_replay.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_realtime.py'
```

Expected: every focused suite reports `OK` with zero failures/errors.

- [ ] **Step 3: Run full static and regression verification**

```bash
conda run -n umetrack python -m unittest discover -s tests
conda run -n umetrack python -m py_compile \
  lib/realtime/yolo_bootstrap.py \
  lib/realtime/yolo_state.py \
  lib/realtime/overlay.py \
  run_yolo_obb_umetrack_replay.py \
  run_yolo_obb_umetrack_realtime.py
git diff --check
```

Expected: full suite `OK`, compilation exits 0, and `git diff --check` emits no
output.

- [ ] **Step 4: Run a bounded live T265 acceptance test**

With the T265 connected and the user ready to show left-only, right-only, both,
and rejoin states:

```bash
env MPLCONFIGDIR=/private/tmp/umetrack-mpl \
    XDG_CACHE_HOME=/private/tmp/umetrack-cache \
conda run -n umetrack python run_yolo_obb_umetrack_realtime.py \
  --calibration /Users/nishiyi/Documents/FYP/T265-dataset/t265_calibration.json \
  --yolo-model /Users/nishiyi/Documents/FYP/best.pt \
  --preview --json-output --max-frames 300
```

Expected visual result: no landmark ghost for a missing hand; pink ROI always
matches pink `R/1` landmarks; green ROI always matches green `L/0` landmarks;
one hand can disappear/rejoin without resetting the other.

Expected log result: 300 JSON frames, no `error`, non-empty one-hand and two-hand
tracking periods, valid 21x3 landmarks for displayed hands, and detector cadence
near the configured 10/30-frame schedule rather than a recovering-hand hot loop.

- [ ] **Step 5: Commit documentation and any acceptance-only test adjustment**

```bash
git add README.md tests/test_yolo_obb_pipeline.py tests/test_yolo_obb_replay.py tests/test_yolo_obb_realtime.py
git commit -m "Document stable realtime hand tracking"
```

