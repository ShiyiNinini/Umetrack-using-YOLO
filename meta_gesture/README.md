# Meta Quest hand gesture runtime

This package contains the Python recognition code used by the Quest Gallery Demo, plus the Unity tracking/TCP scripts under `../unity/Runtime`. It is a self-contained snapshot with NumPy as its only third-party runtime dependency; the YOLO/T265 inference stack is not needed to recognize Quest-provided joints.

## Current live profile

```text
Quest XR Hands, right hand, 21 tracking-space landmarks (metres)
  -> QuestHandTcpBridge, TCP 127.0.0.1:8765 in headset
  -> adb reverse tcp:8765 tcp:8766
  -> meta_gesture.relay, computer port 8766 (0.10 s return hold)
  -> meta_gesture.server, computer port 8765 (baseline 0.20 s)
  -> gesture_result_v1 JSONL -> Unity interaction consumer
```

The relay replaces only swipe events. Click, thumb and number states/events come from the baseline engine. The original bytecode constant patch is now an explicit `return_hold_s` constructor argument, and machine-specific absolute imports are ordinary package imports. Normalization is not used as spatial coordinates: the adapter converts raw tracking-space metres to millimetres without mirroring or rotating the landmarks.

## Start from a fresh checkout

Tested with CPython 3.9 and NumPy. Run these commands from the repository root:

```bash
git clone --branch meta_gesture --single-branch https://github.com/ShiyiNinini/Umetrack-with-YOLO-roi.git
cd Umetrack-with-YOLO-roi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r meta_gesture/requirements.txt
```

Start the baseline service in one terminal:

```bash
python -u -m meta_gesture.server --mode meta_all --port 8765
```

Start the live return candidate in another terminal using the same environment:

```bash
python -u -m meta_gesture.relay --port 8766 --upstream-port 8765 --return-hold 0.10
```

Connect an authorized Quest USB device and restore the reverse mapping after each reconnect:

```bash
adb devices
adb reverse tcp:8765 tcp:8766
adb reverse --list
```

If several devices are connected, add `-s DEVICE_SERIAL` to each adb command. Wake/unlock the headset, launch the Unity app, show the right hand, and hold a natural forward neutral pose for initial calibration. Check `U21_TCP: connected`, `QUEST_LIVE`, and `CANDIDATE_LIVE` with valid frames before evaluating gestures. A listening port or an empty event array alone does not verify hardware recognition.

Optional local recordings:

```bash
python -u -m meta_gesture.relay --record-dir records/meta_gesture
```

These JSONL recordings are ignored by Git and are not supplied in this branch. Keep the checkout downloaded locally if it is inside an iCloud-synchronized directory; the service needs actual source files to start. The service runs on the computer, not inside iCloud.

## Gesture semantics

| Output | Current Gallery action |
|---|---|
| `single_click` | Pinch/release to activate the hovered target |
| `swipe_left` | Next artwork |
| `swipe_right` | Previous artwork |
| `thumbs_up` | Add the current artwork to Favorites |
| `thumbs_down` | Remove the current artwork from Favorites |
| `number_1` | Enter immersive mode |
| `number_2` | Return to ordinary Home/details |
| `number_3` | Return to ordinary Favorites/details |

These actions are Gallery consumer mappings, not hard-coded into the recognizers. This branch ships the tracking/recognition interface, not the Gallery scene, artwork assets or APK. Unity consumers subscribe to `QuestHandTcpBridge.GestureReceived` and `StaticGestureChanged`. A held static pose can appear in consecutive state snapshots; consumers should avoid repeatedly applying the same action.

## Swipe conditions

`calibrated_meta_swipe.py` wraps `wrist_swing.py`:

- Initial natural-neutral calibration: 0.5 s; head-relative yaw must initially be within 20 degrees of forward when head context is present.
- Four non-thumb fingers extended; fingers approximately horizontal and palm approximately vertical.
- Head-relative yaw is obtained from the XR tracking-space head heading. Missing head pose and fast head turns suspend recognition; world direction is not a fallback.
- Core stability hold 0.20 s, start angular speed 60 deg/s for 0.04 s, minimum travel 20 degrees, average angular speed at least 50 deg/s, candidate duration 0.12–0.9 s.
- Direction consistency at least 0.8; wrist excursion limited to 80 mm in this Meta wrapper.
- The wrapper checks outward completion and actual recovery from the endpoint. The live relay requires 0.10 s stable return while preserving the 0.45 s cooldown.
- Tracking invalidity, segment discontinuity and gaps over 0.25 s reset recognition according to the current profile. No new dropout-bridging experiment from another branch is enabled here.

The positive/negative directions use calibrated headset-relative yaw. A palm's index-to-pinky axis is used for geometry, not as the user's left/right reference. The T265 median-five-point translation recognizer from other branches is a different motion definition and has not replaced this wrist-rotation recognizer.

## Tests and evidence

```bash
python -m unittest discover -s meta_gesture/tests -t .
```

The organized package passes 100 unittest test executions (including fixture cases reused by several suites). Tests cover natural calibration, head-relative swipes, head loss/turns, return-lock behavior, repeated gestures, light/short pinch release, thumbs, numbers, JSONL packet splitting and the two-service TCP route. `SOURCE_SNAPSHOT.json` records source hashes and source-versus-cached-code semantic checks before import cleanup. `REPLAY_PARITY.json` reports a 5,000-frame comparison against the original 0.10 s relay: events, state, reason and metrics matched; 4,992 frames were valid and the sample emitted 16 left/12 right events. These event counts are not an accuracy denominator or a measured success rate.

The original code/profile was tested in the headset. The organized package has regression, loopback and recorded-frame parity evidence; it has not replaced the running service or undergone a new labeled headset trial. Thresholds remain rule-based/provisional, and rule scores are not calibrated probabilities.

## Layout

- `server.py`: baseline recognition service and JSONL transport.
- `relay.py`: current 0.10 s swipe return profile and optional recordings.
- `adapter.py`: Quest frame validation and metres-to-mm conversion.
- `calibrated_meta_swipe.py`, `wrist_swing.py`: calibrated angular swipe lifecycle.
- `meta_single_click.py`, `meta_thumbs.py`, `meta_number.py`: current Quest pose adaptations.
- `core/`, `team_rules/`: snapshotted shared contracts, feature extraction and base rules.
- `tests/`: ported regression tests plus relay integration tests.
- `../unity/Runtime/`: three Unity sender/adapter scripts.
