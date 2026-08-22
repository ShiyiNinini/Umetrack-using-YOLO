# GitHub Release Design: UmeTrack with YOLO ROI

## Goal

Publish the complete, tested YOLO-OBB/UmeTrack project to
`https://github.com/ShiyiNinini/Umetrack-with-YOLO-roi.git` as its `main`
branch, including the selected `best_v4.pt` model and a formal root README.

## Repository Content

The release contains:

- the upstream UmeTrack source and license history;
- the T265 stereo capture and calibration adapters;
- YOLO OBB detection, stereo association, crop-camera bootstrap, continuous
  UmeTrack tracking, watchdog, and adaptive crossing-recovery code;
- realtime and offline replay entry points;
- automated pipeline, replay, realtime, calibration, and overlay tests;
- `models/best_v4.pt` copied from
  `/Users/nishiyi/Documents/FYP/best_v4.pt`;
- the project documentation and design/implementation records.

The device-specific T265 calibration JSON is not published. The README tells
users to export their own calibration and pass its path with `--calibration`.

## README Design

The root README is the public entry point and will contain:

1. project purpose and supported hardware;
2. the complete data flow from native T265 stereo frames to YOLO OBBs,
   stereo identity association, virtual crop cameras, UmeTrack poses, and
   21-point landmarks;
3. normal scheduling: no displayed hands every frame, one displayed hand at
   the 10-frame search cadence, and two stable hands at the 30-frame verify
   cadence;
4. pose-health triggers and one-shot adaptive recovery semantics;
5. strict early two-view seed acceptance, sibling isolation, hidden stale
   landmarks, and the three-anomaly fallback;
6. installation, environment, model, and calibration preparation;
7. portable realtime commands using `models/best_v4.pt`, both with and
   without JSON diagnostics;
8. controls, overlay ownership/colors, diagnostic schema, tests, and known
   limitations;
9. an explicit statement that automated tests passed but live adaptive
   crossing acceptance remains hardware-dependent and must not be overstated.

Commands use repository-relative model paths. They may show the known local
RealSense Python binding path as a macOS troubleshooting option, not as a
portable requirement.

## Git and Remote Strategy

- Preserve the existing upstream and feature commit history.
- Keep the existing `origin` remote pointing at Facebook UmeTrack unchanged.
- Add a separate remote named `yolo-roi` for the user repository.
- The destination is currently empty, so push the reviewed release HEAD to
  `refs/heads/main` without force-pushing or deleting any remote data.
- Do not publish calibration files, JSON logs, recordings, local caches,
  credentials, or unrelated workspace artifacts.

## Validation Before Push

Before the external write:

- verify `best_v4.pt` exists, loads as an OBB model, exposes the expected two
  hand classes, and record its SHA-256;
- confirm the model stays below GitHub's individual-file size limit;
- validate README commands against `--help` and check referenced repository
  paths;
- run the full stdlib unittest suite in the `umetrack` environment;
- run `py_compile` on the changed runtime modules;
- run `git diff --check` and confirm a clean worktree;
- scan tracked changes for obvious secrets, device-specific calibration, logs,
  recordings, and absolute private paths that should not be published;
- inspect the exact commits and files that will be pushed.

After push, verify the remote `main` SHA equals the local release SHA and that
the repository can be read through `git ls-remote`.

## Non-Goals

- Do not change tracking, recovery, model confidence, calibration, or overlay
  behavior as part of packaging.
- Do not rewrite or squash the upstream history.
- Do not remove or repoint the upstream `origin` remote.
- Do not claim successful live recovery from the most recent hardware attempt,
  because that acceptance run was inconclusive when the device was not
  enumerable.
