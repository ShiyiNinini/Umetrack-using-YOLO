# Offline Landmark Feature Extractor Design

**Status:** Approved design baseline, pending written-spec review  
**Date:** 2026-08-23  
**Scope:** Offline extraction from existing YOLO OBB/UmeTrack JSONL, with a realtime-compatible core interface

## Goal

Create an independent landmark feature extraction module that reads accepted
UmeTrack landmark records from JSONL and produces analysis-ready per-hand
features without changing YOLO discovery, UmeTrack tracking, recovery, or the
existing realtime JSONL contract.

The same feature core must later accept a realtime `HandSample`, so realtime
integration replaces only the input adapter. The first milestone is feature
quality analysis, not gesture classification.

## Non-goals

- Do not add gesture rules, gesture labels, or a classifier to the extractor.
- Do not modify YOLO OBB association, crop-camera construction, UmeTrack
  tracking, recovery, or overlay behavior.
- Do not make the extractor depend on T265 capture or camera hardware.
- Do not discard raw landmarks after normalization.
- Do not silently interpolate across missing, hidden, or recovering hand data.

## Repository placement

All new extraction code belongs under the published UmeTrack repository:

```text
Umetrack-with-YOLO-roi/
├── lib/
│   └── landmark_features/
│       ├── __init__.py
│       ├── schema.py
│       ├── jsonl_reader.py
│       ├── normalization.py
│       ├── feature_extractor.py
│       ├── temporal.py
│       └── writers.py
├── tools/
│   ├── extract_landmark_features.py
│   └── visualize_landmark_features.py
├── tests/
│   └── test_landmark_features.py
└── docs/
    ├── landmark-feature-extractor.md
    └── superpowers/
        └── specs/
            └── 2026-08-23-landmark-feature-extractor-design.md
```

The following existing directories remain unchanged by V1:

- `lib/realtime/` — capture, YOLO, recovery, and runtime diagnostics;
- `lib/tracker/` — UmeTrack tracking and pose conversion;
- `run_yolo_obb_umetrack_realtime.py` and
  `run_yolo_obb_umetrack_replay.py` — existing pipeline entrypoints.

`lib/landmark_features/` is a consumer of the public JSONL schema, not an
internal dependency of the tracker. This prevents offline analysis code from
being coupled to UmeTrack pose internals.

## Data flow

```text
Existing UmeTrack JSONL
        │
        ▼
jsonl_reader.py
        │  HandSample
        ▼
FeatureExtractor
   ┌────┼──────────────┐
   ▼    ▼              ▼
raw  local pose   temporal motion
        │              │
        └──────┬───────┘
               ▼
        FrameFeatures
          ├── JSONL
          └── CSV
```

For future realtime use:

```text
UmeTrack runtime output
        ▼
HandSample adapter
        ▼
the same FeatureExtractor
```

## Existing JSONL input contract

The current replay/realtime wrapper serializes one frame record with fields
such as:

```text
record["frame_index"]
record["detection_ran"]
record["tracked_hands"]
record["seeded_hands"]
record["associated_obbs"]
record["diagnostics"]["hands"]["0"]
record["diagnostics"]["hands"]["1"]
```

The per-hand landmark payload is currently read from:

```text
record["diagnostics"]["hands"][hand_id]["landmarks"]
```

The current public schema also provides `tracked`, `lifecycle`,
`pose_health_reason`, `anomaly_streak`, `suspect`, and projected `raw` data.
The `landmarks` field is the accepted UmeTrack `21×3` world landmark array;
the `raw` field is per-view projected diagnostic data and is not the primary
classification coordinate source.

The reader must reject malformed or non-finite landmark arrays. It must not
interpret an absent or hidden hand as a zero-valued hand.

## Canonical internal input: `HandSample`

The parser converts each frame/hand pair into one internal sample:

```text
frame_index: int
timestamp: float
timestamp_source: str
hand_id: int
handedness: "left" | "right" | null
handedness_source: str
landmarks_world_mm: float[21][3] | null
projected_landmarks: mapping[int, {points: float[21][2], visible: bool[21]]] | null
coordinate_frame: str
coordinate_units: str
tracked: bool
lifecycle: str
pose_health_reason: str
suspect: bool
valid: bool
reset_reason: str | null
```

`hand_id` is the stable runtime slot. It must not be silently inferred from a
detector class. Handedness is optional metadata and is separate from the slot
ID. If a configured slot map is used, the output records
`handedness_source="configured_slot_map"`.

### Timestamp policy

The current JSONL output exposes `frame_index` but does not guarantee a
serialized device timestamp. The offline command therefore requires either:

1. an explicit timestamp field already present in the input; or
2. `--fps`, in which case `timestamp = frame_index / fps` and
   `timestamp_source="frame_index_over_fps"`.

The extractor must fail rather than assume a default FPS. Realtime adapters
will provide the actual T265/runtime timestamp and set an appropriate source.

### Validity and segmentation

Raw samples remain representable even when they are invalid for classification.
By default, a sample is feature-valid only when:

- `tracked` is true;
- `landmarks` is finite with shape `(21, 3)`;
- `lifecycle == "tracking"`; and
- `suspect` is false.

Invalid, hidden, recovering, or missing samples produce an explicit invalid
record. The per-hand temporal state is reset on a gap, recovery transition,
identity reset, or malformed sample. No temporal derivative crosses a reset.

## Coordinate contracts

### Raw/global coordinates

`landmarks_world_mm` is preserved exactly as the accepted UmeTrack world
landmark array, with units and coordinate-frame metadata recorded in the
output. Global wrist and palm motion remains available for dynamic gestures.

The palm center is defined as the centroid of the five stable palm points:

```text
(wrist + index_MCP + middle_MCP + ring_MCP + pinky_MCP) / 5
```

The wrist is also retained independently.

### Local normalized coordinates

The local hand frame is constructed per valid sample:

```text
origin = wrist
x-axis = normalized(index_MCP - pinky_MCP)
y-axis = normalized(orthogonal_component(middle_MCP - wrist, x-axis))
z-axis = x-axis cross y-axis
scale  = distance(index_MCP, pinky_MCP)
```

If the frame is degenerate or the scale is non-positive, local features are
marked invalid for that sample; no arbitrary fallback frame is invented.

Normalized landmarks are expressed in this local frame and divided by
`scale`. Raw/global landmarks are never replaced by the normalized values.

Canonical left/right mirroring is an optional pose-only transform applied after
local normalization when handedness is known. It must record whether mirroring
was applied. It must never be applied to global motion features, because it
would reverse the meaning of a left/right swipe.

## V1 features

### Always-preserved data

- frame and timestamp metadata;
- hand ID and handedness metadata;
- validity, lifecycle, health, and reset metadata;
- raw `21×3` world landmarks;
- normalized local `21×3` landmarks when the local frame is valid;
- palm center and wrist position.

### Static pose features

V1 exposes a deliberately small feature set:

- `palm_scale`;
- thumb direction in local coordinates;
- thumb extension normalized by palm scale;
- index, middle, ring, and pinky curl;
- normalized thumb-index fingertip distance.

The exact angle/distance formula for each scalar is implemented once in
`feature_extractor.py`, documented in `docs/landmark-feature-extractor.md`,
and emitted with `feature_version`. Classifier code must not duplicate these
formulas.

### Dynamic features

For valid consecutive samples with a positive time delta, V1 exposes:

- palm displacement and velocity in world coordinates;
- palm displacement and velocity in projected/image coordinates when
  projection data is available;
- index-curl velocity;
- temporal segment ID and derivative validity.

World motion and image motion remain separate. A derivative is invalid when the
time gap exceeds the configured maximum gap or when either endpoint is invalid.
Raw values remain unsmoothed; any optional smoothing applies only to derived
features and records its configuration.

## Output artifacts

The CLI writes two complementary outputs:

### `features.jsonl`

One record per frame/hand pair. It contains arrays, metadata, validity, segment
ID, and all derived features. This is the lossless analysis artifact.

### `features.csv`

One row per frame/hand pair containing scalar features suitable for plots,
statistics, and later classifier experiments. Array-valued landmarks are not
flattened into CSV; they remain in JSONL.

`gesture_label` is not generated by V1. If later annotation is added, it is a
separate nullable field supplied by an annotation step.

## Command-line interface

The first offline command will have this shape:

```bash
conda run -n umetrack python tools/extract_landmark_features.py \
  --input /path/to/t265_tracking.jsonl \
  --output-jsonl /path/to/features.jsonl \
  --output-csv /path/to/features.csv \
  --fps 30 \
  --handedness-map 0:left,1:right
```

The command must report the number of input frames, hand samples, valid pose
samples, invalid samples, temporal resets, and output paths. It must not start
T265, YOLO, UmeTrack, or a GUI.

## Testing and acceptance

`tests/test_landmark_features.py` will cover:

1. current nested JSONL parsing from `diagnostics.hands`;
2. explicit timestamp and `frame_index / fps` timestamp sources;
3. rejection of missing, malformed, non-finite, and wrong-shaped landmarks;
4. translation and scale behavior of local normalization;
5. degenerate local-frame handling;
6. independent left/right hand temporal buffers;
7. no derivative across missing/recovery/identity-reset gaps;
8. deterministic feature values for synthetic landmarks;
9. JSONL/CSV output schema and finite numeric serialization;
10. preservation of raw landmarks and health metadata.

Acceptance requires that a representative existing tracking JSONL can be read
without modifying the tracking pipeline, that output is deterministic on a
second run, and that all invalid/recovery transitions are visible in the
output rather than silently converted into valid zeros.

## Future realtime adapter

The realtime integration will add only an adapter at the pipeline boundary:

```text
UmeTrack output
    → HandSample
    → FeatureExtractor.process(sample)
    → future classifier
```

The offline JSONL reader and realtime adapter must share `schema.HandSample`.
The feature formulas, temporal state rules, and output semantics must remain
unchanged. Realtime integration is a separate milestone after offline feature
distribution has been measured.
