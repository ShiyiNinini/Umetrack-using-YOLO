# GitHub Project Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the complete YOLO-OBB/UmeTrack project, bundled `best_v4.pt` model, and a formal portable README to the empty `ShiyiNinini/Umetrack-with-YOLO-roi` GitHub repository as `main`.

**Architecture:** Keep the upstream `origin` untouched and package the reviewed feature branch as a self-contained release. Add the selected model under `models/`, replace the root README's mixed historical instructions with a clear YOLO-only entry point while retaining upstream attribution, validate every artifact locally, then push the exact reviewed HEAD through a separate `yolo-roi` remote and verify the remote SHA.

**Tech Stack:** Git, GitHub HTTPS remote, Markdown, Python 3.9, Conda, Ultralytics YOLO OBB, UmeTrack, Intel RealSense T265.

---

## File structure

- Create `models/best_v4.pt`: selected two-class YOLO OBB weights.
- Replace `README.md`: public installation, architecture, runtime, recovery, diagnostics, tests, and attribution guide.
- Keep `LICENSE`, upstream source, runtime code, tests, design documents, and implementation plans unchanged.
- Do not add the device-specific calibration JSON, recordings, JSONL logs, screenshots, caches, or local environment files.

### Task 1: Package and validate the selected YOLO model

**Files:**
- Create: `models/best_v4.pt`

- [ ] **Step 1: Verify the source model before copying**

```bash
test -f /Users/nishiyi/Documents/FYP/best_v4.pt
ls -lh /Users/nishiyi/Documents/FYP/best_v4.pt
shasum -a 256 /Users/nishiyi/Documents/FYP/best_v4.pt
```

Expected: file size is about 5.7 MB and SHA-256 is
`7579fe80a8e7a1b5ba6b9ae57f9fe1014d578a5df85cb8251b786b1ab45972a9`.

- [ ] **Step 2: Load the model and verify its contract**

```bash
conda run -n umetrack python -c \
  "from ultralytics import YOLO; m=YOLO('/Users/nishiyi/Documents/FYP/best_v4.pt'); print(m.task); print(m.names)"
```

Expected:

```text
obb
{0: 'left_hand', 1: 'right_hand'}
```

- [ ] **Step 3: Copy the reviewed binary asset**

```bash
mkdir -p models
cp /Users/nishiyi/Documents/FYP/best_v4.pt models/best_v4.pt
```

Binary assets cannot be created through a text patch; use a direct byte-for-byte
copy, then verify both hashes match:

```bash
shasum -a 256 /Users/nishiyi/Documents/FYP/best_v4.pt models/best_v4.pt
cmp /Users/nishiyi/Documents/FYP/best_v4.pt models/best_v4.pt
```

Expected: identical hashes and `cmp` exits 0.

- [ ] **Step 4: Commit the model separately**

```bash
git add models/best_v4.pt
git commit -m "Add best v4 YOLO OBB model"
```

### Task 2: Write the formal public README

**Files:**
- Replace: `README.md`

- [ ] **Step 1: Replace the mixed upstream/research README with a project entry point**

The new README must use this exact section order:

```markdown
# UmeTrack with YOLO OBB ROI

## Overview
## System Pipeline
## Recognition and Recovery Logic
### Detector scheduling
### Pose-health checks
### Strict early recovery
## Repository Layout
## Requirements
## Installation
## Prepare T265 Calibration
## Run Realtime Tracking
### Preview without JSON output
### Preview with JSON diagnostics
## Controls and Overlay Identity
## JSON Diagnostics
## Offline Replay
## Tests
## Known Limitations
## Upstream UmeTrack Attribution
## License
```

The overview must state that YOLO OBB is the only discovery/recovery detector
in `run_yolo_obb_umetrack_realtime.py`; UmeTrack performs continuous pose
tracking; MediaPipe/Palm is not part of this entry point; one or two hands are
supported independently.

- [ ] **Step 2: Document the complete pipeline and state-dependent cadence**

Include this portable flow:

```text
T265 native 848x800 Y8 stereo
  -> YOLO OBB in both views
  -> stereo geometry and hand-identity association
  -> per-hand/per-view PinholePlaneCameraModel crop cameras
  -> one UmeTrack track call
  -> 21x3 world landmarks
  -> accepted-association preview and optional JSON diagnostics
```

Include this exact scheduling table:

| Public tracking state | YOLO cadence |
|---|---|
| No displayed hands | Every processed frame |
| One displayed hand | `search_interval=10` |
| Two stable displayed hands | `verify_interval=30` |
| New tracking-only pose anomaly | One forced attempt on the next processed frame |

Explain the three pose-health triggers with strict boundaries: tracker output
missing, more than 50% projected landmarks outside either view, and wrist jump
greater than 150 mm. State that exact 50%/150 mm remain healthy.

- [ ] **Step 3: Document early recovery without overclaiming**

State explicitly:

- the suspect stale wrist is excluded from bootstrap identity context;
- the healthy sibling remains in the temporal identity context;
- both stereo views, crop-camera geometry, finite pose/depth, and projected-OBB
  watchdog validity are required;
- accepted candidates restore only their hand;
- rejected candidates reset/recover only their hand;
- unavailable candidates retain hidden internal grace and the three-anomaly
  fallback without an immediate YOLO hot loop;
- hidden poses never render landmarks or accepted OBBs;
- live recovery performance must be measured on the target T265 and is not
  claimed from automated tests alone.

- [ ] **Step 4: Add portable commands**

The no-JSON command must be:

```bash
conda run --no-capture-output -n umetrack \
  python run_yolo_obb_umetrack_realtime.py \
    --calibration /absolute/path/to/t265_calibration.json \
    --yolo-model models/best_v4.pt \
    --preview
```

The diagnostic command must be:

```bash
conda run --no-capture-output -n umetrack \
  python run_yolo_obb_umetrack_realtime.py \
    --calibration /absolute/path/to/t265_calibration.json \
    --yolo-model models/best_v4.pt \
    --preview --json-output \
    --verify-interval 30 --search-interval 10 \
  > /absolute/path/to/t265_tracking.jsonl
```

Document `S`, `R`, `Q`, and `Esc`, the fixed green `L/0` and saturated-pink
`R/1` ownership colors, and the macOS source-binding fallback via
`PYTHONPATH=/absolute/path/to/librealsense/build-py39/wrappers/python`.

- [ ] **Step 5: Preserve attribution and license guidance**

Link to `facebookresearch/UmeTrack`, its paper, and the repository `LICENSE`.
Distinguish upstream research code from the YOLO/T265 integration without
removing copyright or attribution.

- [ ] **Step 6: Validate README paths, flags, and private-path removal**

```bash
conda run -n umetrack python run_yolo_obb_umetrack_realtime.py --help
test -f models/best_v4.pt
test -f tools/export_t265_calibration.py
test -f run_yolo_obb_umetrack_replay.py
rg -n "/Users/nishiyi|T265-dataset/t265_calibration|/private/tmp" README.md
```

Expected: every documented flag/file exists, and the final `rg` prints nothing.

- [ ] **Step 7: Commit the README**

```bash
git add README.md
git commit -m "Document YOLO OBB UmeTrack pipeline"
```

### Task 3: Run the complete pre-publication gate

**Files:**
- Verify only; no planned edits.

- [ ] **Step 1: Run focused and full tests**

```bash
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_pipeline.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_replay.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_yolo_obb_realtime.py'
conda run -n umetrack python -m unittest discover -s tests -p 'test_*.py'
```

Expected baseline: pipeline 92, replay 85, realtime 10, and full suite 265 tests,
all `OK`.

- [ ] **Step 2: Compile changed runtime modules**

```bash
conda run -n umetrack python -m py_compile \
  lib/realtime/yolo_state.py \
  run_yolo_obb_umetrack_replay.py \
  run_yolo_obb_umetrack_realtime.py
git diff --check
```

Expected: exit 0 and no diff-check output.

- [ ] **Step 3: Scan the exact release tree**

```bash
git status --short --branch
git ls-files | rg '(\.jsonl$|\.mp4$|\.mov$|t265_calibration\.json$|__pycache__|\.DS_Store$)'
git grep -nE '(ghp_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+|BEGIN (RSA|OPENSSH) PRIVATE KEY)'
git count-objects -vH
git log --oneline main..HEAD
```

Expected: clean worktree; no tracked runtime logs, recordings, device
calibration, caches, or obvious credentials. Any existing upstream sample media
must be identified separately rather than silently removed.

- [ ] **Step 4: Independently review the release**

Request a spec-compliance review followed by a code/release-quality review of
the README, model contract/hash, diff scope, tests, secret scan, attribution,
and push plan. Fix all Critical/Important findings and re-run this gate.

### Task 4: Publish to the empty GitHub repository and verify it

**Files:**
- External Git refs only; no planned file edits.

- [ ] **Step 1: Reconfirm the destination remains empty**

```bash
git ls-remote --heads https://github.com/ShiyiNinini/Umetrack-with-YOLO-roi.git
```

Expected: no branch refs. If any ref now exists, stop and compare histories;
do not overwrite it.

- [ ] **Step 2: Add a dedicated remote without modifying upstream origin**

```bash
git remote get-url origin
git remote add yolo-roi https://github.com/ShiyiNinini/Umetrack-with-YOLO-roi.git
git remote -v
```

Expected: `origin` still points to Facebook UmeTrack; `yolo-roi` points to the
user repository. If `yolo-roi` already exists, verify its URL instead of adding
it again.

- [ ] **Step 3: Push reviewed HEAD to remote main**

```bash
git push -u yolo-roi HEAD:main
```

Do not use `--force`. Expected: a new remote `main` branch is created.

- [ ] **Step 4: Verify remote integrity**

```bash
git rev-parse HEAD
git ls-remote yolo-roi refs/heads/main
git status --short --branch
```

Expected: local HEAD SHA exactly equals remote `refs/heads/main`; worktree is
clean. Report the repository URL, branch, release SHA, model SHA-256, test
counts, and hardware-acceptance limitation.

## Final release checklist

- [ ] Target repository was empty immediately before push.
- [ ] `origin` still points to Facebook UmeTrack.
- [ ] No force push or history rewrite was used.
- [ ] `models/best_v4.pt` loads as OBB with classes 0/1 and matches the recorded hash.
- [ ] README uses portable paths and accurately describes current code.
- [ ] Calibration, recordings, logs, caches, secrets, and private absolute paths are absent.
- [ ] Full unittest suite, compilation, and diff checks pass immediately before push.
- [ ] Remote `main` SHA equals the reviewed local release SHA.
