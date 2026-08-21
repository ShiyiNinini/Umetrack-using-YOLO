# Right-Hand Deep Pink Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render the right-hand `R/1` OBB and UmeTrack landmarks in Deep Pink RGB `#FF007F` without changing tracking behavior.

**Architecture:** Keep the existing centralized `HAND_STYLES` mapping as the single source of truth for overlay ownership colors. Change only hand index `1` to OpenCV BGR `(127, 0, 255)` so every existing OBB, landmark, connection, and label renderer receives the same color automatically.

**Tech Stack:** Python 3.9, OpenCV BGR colors, NumPy, stdlib `unittest`, Conda environment `umetrack`.

---

## File Structure

- Modify `lib/realtime/overlay.py`: update the central right-hand color constant.
- Modify `tests/test_realtime_pipeline.py`: pin both hand colors and labels to prevent visual identity regressions.

### Task 1: Change and verify the right-hand owner color

**Files:**
- Modify: `tests/test_realtime_pipeline.py:1030-1035`
- Modify: `lib/realtime/overlay.py:31-34`

- [ ] **Step 1: Strengthen the existing style test so it fails against the current magenta**

Replace the current `test_hand_styles_use_distinct_colors_and_labels` body with exact color and label assertions:

```python
def test_hand_styles_use_distinct_colors_and_labels(self):
    self.assertEqual(HAND_STYLES[0].color, (0, 255, 0))
    self.assertEqual(HAND_STYLES[1].color, (127, 0, 255))
    self.assertEqual(HAND_STYLES[0].label, "L/0")
    self.assertEqual(HAND_STYLES[1].label, "R/1")
```

- [ ] **Step 2: Run the focused test and confirm the expected RED result**

Run:

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_realtime_pipeline.py'
```

Expected: FAIL because the current right-hand color is `(255, 0, 255)`, not `(127, 0, 255)`.

- [ ] **Step 3: Make the minimal centralized color change**

Change only the hand-index `1` entry in `lib/realtime/overlay.py`:

```python
HAND_STYLES = {
    0: HandStyle((0, 255, 0), "L/0"),
    1: HandStyle((127, 0, 255), "R/1"),
}
```

- [ ] **Step 4: Run focused overlay and YOLO realtime tests**

Run:

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_realtime_pipeline.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_*.py'
```

Expected: both commands finish with `OK`.

- [ ] **Step 5: Run full static and regression verification**

Run:

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_*.py'
conda run -n umetrack python -m py_compile lib/realtime/overlay.py tests/test_realtime_pipeline.py
git diff --check
```

Expected: the full suite finishes with `OK`; compilation and diff checks exit successfully with no output.

- [ ] **Step 6: Commit the implementation**

```bash
git add lib/realtime/overlay.py tests/test_realtime_pipeline.py
git commit -m "style: use deep pink for right hand overlays"
```
