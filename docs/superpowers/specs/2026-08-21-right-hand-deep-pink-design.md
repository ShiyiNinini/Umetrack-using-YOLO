# Right-Hand Deep Pink Display Design

## Goal

Make the right-hand `R/1` overlay appear as a saturated, clearly pink color on the T265 grayscale preview.

## Scope

- Change the shared right-hand display color from RGB `#FF00FF` to Deep Pink RGB `#FF007F`.
- Store the new color in OpenCV BGR order as `(127, 0, 255)`.
- Apply it through the existing `HAND_STYLES[1]` mapping so the right-hand OBB, landmark points, landmark connections, and text labels remain visually consistent.
- Keep the left-hand `L/0` color unchanged at green.

## Non-Goals

- No changes to YOLO inference, confidence thresholds, UmeTrack tracking, stereo association, hand identity, recovery cadence, or preview controls.
- No new command-line color option or configuration file.
- No changes to recorded raw T265 frames.

## Implementation Boundary

Update only the central right-hand color entry in `lib/realtime/overlay.py`, following the existing shared-style architecture. Do not add a second color path for landmarks or OBB rendering.

## Verification

- Add or update a focused overlay test that asserts the right-hand color is BGR `(127, 0, 255)` wherever the shared style is used.
- Confirm the left-hand style remains BGR `(0, 255, 0)`.
- Run the focused realtime/overlay test suite and the full unit-test suite.
- Run Python compilation and `git diff --check` on changed files.

## Acceptance Criteria

The realtime preview renders every accepted right-hand `R/1` OBB and landmark overlay in Deep Pink `#FF007F`, while left-hand rendering and all detection/tracking behavior remain unchanged.
