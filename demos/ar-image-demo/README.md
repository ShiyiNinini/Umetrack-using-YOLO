# Clarity: local gesture-controlled media demo

Run commands from the repository root. This standalone demo reuses the registered gesture engine without changing its interface. It is a research prototype, not a clinical application.

## Preview without a camera

```sh
python demos/ar-image-demo/server.py
```

Open http://127.0.0.1:8765. Use simulated thumbs up twice to reach the workspace, then choose simulated left/right poses. Move over the simulation pad to test cursor movement.

## Live T265

Activate your existing UmeTrack environment. Close other applications using the camera, then run:

```sh
python tools/export_t265_calibration.py --output t265_calibration.json
python demos/ar-image-demo/server.py --live --calibration t265_calibration.json --model models/fine2.pt --device 0
```

Use calibration exported from the actual device. The existing repository dependencies, model checkpoint and pretrained UmeTrack weights are required. No extra web framework or npm installation is needed. `--device 0` selects NVIDIA GPU 0 for YOLO. On a machine without CUDA, choose an available detector device, such as `--device cpu`; the existing UmeTrack runtime controls its own device selection. CPU performance will differ.

Repository location is detected from this demo folder, so no personal Windows paths are needed. `--repo PATH` overrides it; calibration and model paths resolve relative to the repository unless absolute. `--port 8766` changes the HTTP port. Tracking starts at server startup. Ctrl+C stops the server; wait for camera release before starting another camera program.

## Controls

- Welcome: thumbs up opens the guide. Show a neutral tracked hand for about one second, then thumbs up again to enter the workspace.
- Right hand 1: move the page cursor using the index fingertip. Relax to reposition, then show 1 again to resume without jumping.
- Right hand 2: hold to zoom in; right hand 3: hold to zoom out.
- Left thumbs up: hold to rotate clockwise; left thumbs down: counterclockwise.
- Swipe left: next gallery file; swipe right: previous (experimental, `--swipe-config`, default `configs/swipe_experimental.json`). Hold an open hand still first and return slowly. Swipes from a hand that showed a number or thumbs pose in the last 0.5 s are ignored, so cursor movement does not change files.
- Release or tracking loss pauses movement. Rotation and zoom can operate together.
- Select media, gallery selection and video playback use mouse controls. The page cursor does not click or control the operating-system pointer.

Number 1 is index only; 2 is index + middle with thumb tucked; 3 is index + middle + ring with thumb tucked.

## Images and videos

Up to 12 files: JPG/PNG/WebP up to 20 MB each; MP4/WebM/OGV/MOV up to 250 MB each. Browser codec support determines playback. Videos start paused and muted; playback controls stay outside the transformed media. Files stay in browser memory and are never uploaded to the Python server. Refresh clears the session.

Zoom preserves the content point under the page cursor inside the viewer; outside it, zoom uses the viewer centre. Rotation stays around the media centre. Reset view and choosing another file reset zoom, rotation and translation. Resizing recentres translation.

## Implementation and limitations

`server.py` serves an explicit asset allowlist on loopback and wraps the existing tracking runtime in-process. `app.js` manages local media and page state; `controls.js` handles gesture interaction. Shared classifiers are unchanged. The bridge depends on the runtime's private preview helper and diagnostic projection structure.

Only the latest state and JPEG are retained. Right index tip uses landmark 1 projected into the left fisheye view. Camera preview is capped at 5 Hz; state polling is 20 Hz. Stale data older than 350 ms pauses controls. Right-hand motion has smoothing, a dead zone, large-jump rejection and adjustable sensitivity. Camera-based accuracy and latency require physical testing; synthetic checks do not establish accuracy.

After frontend edits refresh the browser. After server edits restart the server. Stop any older demo server first, particularly one launched from an external outputs folder, so this repository version owns the port and camera. Do not commit personal recordings, uploaded media, calibration exports or environment directories as part of this demo.
