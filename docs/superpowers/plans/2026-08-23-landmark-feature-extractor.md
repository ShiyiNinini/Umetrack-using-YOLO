# Offline Landmark Feature Extractor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `subagent-driven-development` (recommended) or `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone offline JSONL-to-features tool whose core accepts a realtime-compatible `HandSample` and emits lossless JSONL plus scalar CSV features.

**Architecture:** Add a focused `lib/landmark_features/` package. A JSONL reader converts the existing nested `diagnostics.hands` records into validated `HandSample` objects; normalization and temporal modules feed a stateful `FeatureExtractor`; writers and CLI produce analysis artifacts. Existing YOLO, UmeTrack, recovery, and realtime entrypoints remain unchanged.

**Tech Stack:** Python, NumPy, dataclasses, stdlib `unittest`, JSONL, CSV, Matplotlib for optional visualization, the existing `umetrack` Conda environment.

---

## File map and ownership

| File | Responsibility | Must not own |
|---|---|---|
| `lib/landmark_features/schema.py` | Landmark indices, `HandSample`, `FrameFeatures`, version constants | JSON parsing or feature formulas |
| `lib/landmark_features/jsonl_reader.py` | Current nested JSONL schema, timestamps, validity, reset markers | NumPy feature calculations or temporal derivatives |
| `lib/landmark_features/normalization.py` | Palm center, local frame, scale, normalized/canonical pose | Per-frame history or CSV writing |
| `lib/landmark_features/temporal.py` | Per-hand buffers, segment IDs, finite-difference motion | Static pose formulas |
| `lib/landmark_features/feature_extractor.py` | Static pose and dynamic feature formulas | File I/O or gesture classification |
| `lib/landmark_features/writers.py` | JSONL/CSV serialization and summary counts | Tracking or camera access |
| `tools/extract_landmark_features.py` | CLI orchestration only | Feature definitions |
| `tools/visualize_landmark_features.py` | Read CSV and produce diagnostic plots | Runtime tracking |
| `tests/test_landmark_features.py` | Unit and integration coverage for all modules | Hardware-dependent tests |
| `docs/landmark-feature-extractor.md` | User-facing schema, formulas, commands, artifact interpretation | Implementation-only notes |

Do not place new files in `lib/realtime/`, `lib/tracker/`, or the existing
YOLO/UmeTrack entrypoints for this milestone.

## Task 1: Define the typed landmark sample contract

**Files:**
- Create: `lib/landmark_features/__init__.py`
- Create: `lib/landmark_features/schema.py`
- Test: `tests/test_landmark_features.py`

- [ ] **Step 1: Write failing schema tests**

Add tests that require:

```python
from lib.landmark_features.schema import (
    FEATURE_VERSION,
    LANDMARK_INDEX,
    FrameFeatures,
    HandSample,
)


class SchemaTests(unittest.TestCase):
    def test_canonical_landmark_order_has_21_named_points(self):
        self.assertEqual(len(LANDMARK_INDEX), 21)
        self.assertEqual(LANDMARK_INDEX["wrist"], 0)
        self.assertEqual(LANDMARK_INDEX["thumb_tip"], 4)
        self.assertEqual(LANDMARK_INDEX["index_tip"], 8)
        self.assertEqual(LANDMARK_INDEX["middle_tip"], 12)
        self.assertEqual(LANDMARK_INDEX["ring_tip"], 16)
        self.assertEqual(LANDMARK_INDEX["pinky_tip"], 20)

    def test_hand_sample_requires_explicit_timestamp_source_and_coordinate_metadata(self):
        sample = HandSample(
            frame_index=3,
            timestamp=0.1,
            timestamp_source="frame_index_over_fps",
            hand_id=0,
            handedness=None,
            handedness_source="unknown",
            landmarks_world_mm=None,
            projected_landmarks=None,
            coordinate_frame="umetrack_world",
            coordinate_units="mm",
            tracked=False,
            lifecycle="absent",
            pose_health_reason="not_evaluated",
            suspect=False,
            valid=False,
            reset_reason="missing_hand",
        )
        self.assertEqual(sample.hand_id, 0)
        self.assertFalse(sample.valid)

    def test_frame_features_exposes_version_and_segment(self):
        result = FrameFeatures(frame_index=0, hand_id=0, feature_version=FEATURE_VERSION)
        self.assertEqual(result.segment_id, 0)
        self.assertEqual(result.feature_version, FEATURE_VERSION)
```

- [ ] **Step 2: Run the focused test and verify it fails**

Run from `/Users/nishiyi/Documents/FYP/Umetrack-with-YOLO-roi`:

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.SchemaTests -v
```

Expected: import/attribute failures because the new package does not yet
exist.

- [ ] **Step 3: Implement the schema only**

Use an explicit complete index map rather than relying on comments or numeric
indexes. The required map is:

```python
LANDMARK_INDEX = {
    "wrist": 0,
    "thumb_cmc": 1,
    "thumb_mcp": 2,
    "thumb_ip": 3,
    "thumb_tip": 4,
    "index_mcp": 5,
    "index_pip": 6,
    "index_dip": 7,
    "index_tip": 8,
    "middle_mcp": 9,
    "middle_pip": 10,
    "middle_dip": 11,
    "middle_tip": 12,
    "ring_mcp": 13,
    "ring_pip": 14,
    "ring_dip": 15,
    "ring_tip": 16,
    "pinky_mcp": 17,
    "pinky_pip": 18,
    "pinky_dip": 19,
    "pinky_tip": 20,
}
```

Define `HandSample` as a frozen dataclass with the fields in the approved spec,
including optional `projected_landmarks`, `coordinate_frame`, and
`coordinate_units`. Define `FrameFeatures` with this stable constructor and
default values:

```python
@dataclass(frozen=True)
class FrameFeatures:
    frame_index: int
    hand_id: int
    feature_version: str = FEATURE_VERSION
    timestamp: float | None = None
    timestamp_source: str = "unknown"
    valid: bool = False
    segment_id: int = 0
    raw_landmarks_world_mm: np.ndarray | None = None
    normalized_landmarks: np.ndarray | None = None
    pose: Mapping[str, float | None] = field(default_factory=dict)
    motion: Mapping[str, float | None] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)
```

Set `FEATURE_VERSION = "v1"` and keep the dataclass independent of file I/O.

- [ ] **Step 4: Run the focused test and verify it passes**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.SchemaTests -v
```

Expected: all schema tests pass.

- [ ] **Step 5: Commit the contract**

```bash
git add lib/landmark_features/__init__.py lib/landmark_features/schema.py tests/test_landmark_features.py
git commit -m "feat: define landmark feature sample schema"
```

## Task 2: Parse existing UmeTrack JSONL into `HandSample`

**Files:**
- Create: `lib/landmark_features/jsonl_reader.py`
- Modify: `tests/test_landmark_features.py`

- [ ] **Step 1: Add failing reader tests**

Use a temporary JSONL record matching the current public structure:

```python
def make_record(frame_index, hand_payload):
    return {
        "frame_index": frame_index,
        "detection_ran": False,
        "tracked_hands": [0] if hand_payload.get("tracked") else [],
        "seeded_hands": [],
        "associated_obbs": {},
        "diagnostics": {"hands": {"0": hand_payload, "1": {
            "tracked": False,
            "landmarks": None,
            "raw": None,
            "pose_health_reason": "not_evaluated",
            "lifecycle": "absent",
            "anomaly_streak": 0,
            "suspect": False,
        }}},
    }


class JsonlReaderTests(unittest.TestCase):
    def test_reads_nested_landmarks_and_frame_index_over_fps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tracking.jsonl"
            points = [[float(i), 0.0, 1.0] for i in range(21)]
            payload = {
                "tracked": True,
                "landmarks": points,
                "raw": {"0": {"points": [[0.0, 0.0]] * 21,
                               "visible": [True] * 21}},
                "pose_health_reason": "ok",
                "lifecycle": "tracking",
                "anomaly_streak": 0,
                "suspect": False,
            }
            path.write_text(json.dumps(make_record(1, payload)) + "\n")
            samples = list(iter_hand_samples(path, fps=20.0))
            sample = next(item for item in samples if item.hand_id == 0)
            self.assertAlmostEqual(sample.timestamp, 0.05)
            self.assertEqual(sample.timestamp_source, "frame_index_over_fps")
            self.assertEqual(sample.landmarks_world_mm.shape, (21, 3))
            self.assertEqual(sample.coordinate_frame, "umetrack_world")
            self.assertTrue(sample.valid)

    def test_requires_fps_when_input_has_no_timestamp(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tracking.jsonl"
            path.write_text(json.dumps(make_record(0, {
                "tracked": False, "landmarks": None, "raw": None,
                "pose_health_reason": "not_evaluated", "lifecycle": "absent",
                "anomaly_streak": 0, "suspect": False,
            })) + "\n")
            with self.assertRaisesRegex(ValueError, "fps"):
                list(iter_hand_samples(path, fps=None))

    def test_emits_invalid_sample_without_zero_filling(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tracking.jsonl"
            payload = {
                "tracked": False, "landmarks": None, "raw": None,
                "pose_health_reason": "tracker_output_missing",
                "lifecycle": "absent", "anomaly_streak": 1, "suspect": True,
            }
            path.write_text(json.dumps(make_record(0, payload)) + "\n")
            sample = next(item for item in iter_hand_samples(path, fps=30.0)
                          if item.hand_id == 0)
            self.assertFalse(sample.valid)
            self.assertIsNone(sample.landmarks_world_mm)

    def test_rejects_wrong_shape_or_nonfinite_landmarks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tracking.jsonl"
            bad_shape = {
                "tracked": True, "landmarks": [[0.0, 0.0]], "raw": None,
                "pose_health_reason": "ok", "lifecycle": "tracking",
                "anomaly_streak": 0, "suspect": False,
            }
            path.write_text(json.dumps(make_record(0, bad_shape)) + "\n")
            with self.assertRaisesRegex(ValueError, "21"):
                list(iter_hand_samples(path, fps=30.0))

            bad_finite = dict(bad_shape)
            bad_finite["landmarks"] = [[float(i), 0.0, 1.0] for i in range(21)]
            bad_finite["landmarks"][0][0] = float("nan")
            path.write_text(json.dumps(make_record(0, bad_finite)) + "\n")
            with self.assertRaisesRegex(ValueError, "finite"):
                list(iter_hand_samples(path, fps=30.0))
```

- [ ] **Step 2: Run the reader tests and verify they fail**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.JsonlReaderTests -v
```

Expected: import failure for `jsonl_reader`.

- [ ] **Step 3: Implement the reader**

Expose:

```python
def iter_hand_samples(
    path: str | Path,
    *,
    fps: float | None,
    hand_ids: tuple[int, ...] = (0, 1),
    handedness: Mapping[int, str] | None = None,
) -> Iterator[HandSample]:
    ...
```

Implementation rules:

1. Read one JSON object per non-empty line.
2. Require a non-negative integer `frame_index`.
3. Prefer a finite top-level `timestamp` if present; otherwise require finite
   positive `fps` and derive `frame_index / fps`.
4. Read hand payloads from `diagnostics.hands[str(hand_id)]`.
5. Convert valid arrays to `np.float64` with exact shape `(21, 3)` and finite
   values; leave missing arrays as `None` for invalid samples.
6. Preserve `raw` projected points as optional `projected_landmarks` without
   using them as the primary 3D landmark source.
7. Set `coordinate_frame="umetrack_world"` and `coordinate_units="mm"` for
   accepted UmeTrack landmarks.
8. Set `valid` only for tracked, finite, non-suspect samples with lifecycle
   `tracking`; do not convert invalid samples to zero arrays.
9. Emit `reset_reason="frame_gap"` when frame indices are non-contiguous,
   `"recovery_started"` on a transition into `recovering`, and
   `"invalid_or_missing"` when a previously valid hand becomes invalid.
10. Use the optional mapping only for metadata; never use detector classes to
    infer identity.

- [ ] **Step 4: Run reader tests and commit**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.JsonlReaderTests -v
git add lib/landmark_features/jsonl_reader.py tests/test_landmark_features.py
git commit -m "feat: parse UmeTrack landmark JSONL"
```

Expected: all reader tests pass.

## Task 3: Implement local normalization and pose primitives

**Files:**
- Create: `lib/landmark_features/normalization.py`
- Modify: `tests/test_landmark_features.py`

- [ ] **Step 1: Add failing normalization tests**

Add tests for these public functions:

```python
def make_non_degenerate_hand():
    points = np.zeros((21, 3), dtype=float)
    points[0] = [0.0, 0.0, 0.0]
    points[5] = [40.0, 0.0, 0.0]
    points[9] = [20.0, 35.0, 0.0]
    points[17] = [-40.0, 0.0, 0.0]
    for mcp, pip, dip, tip, x in (
        (5, 6, 7, 8, 40.0),
        (9, 10, 11, 12, 20.0),
        (13, 14, 15, 16, 0.0),
        (17, 18, 19, 20, -40.0),
    ):
        points[mcp] = [x, 0.0, 0.0]
        points[pip] = [x, 30.0, 0.0]
        points[dip] = [x, 60.0, 0.0]
        points[tip] = [x, 90.0, 0.0]
    points[1:5] = [[-10.0, 5.0, 0.0], [-20.0, 25.0, 0.0],
                   [-30.0, 45.0, 0.0], [-35.0, 65.0, 0.0]]
    return points


def test_translation_does_not_change_normalized_landmarks(self):
    base = make_non_degenerate_hand()
    shifted = base + np.array([100.0, -40.0, 250.0])
    self.assertTrue(np.allclose(normalize_landmarks(base).points,
                                normalize_landmarks(shifted).points))

def test_uniform_scale_does_not_change_normalized_landmarks(self):
    base = make_non_degenerate_hand()
    scaled = base * 3.0
    self.assertTrue(np.allclose(normalize_landmarks(base).points,
                                normalize_landmarks(scaled).points))

def test_degenerate_palm_returns_invalid_result(self):
    points = np.zeros((21, 3), dtype=float)
    self.assertFalse(normalize_landmarks(points).valid)
```

- [ ] **Step 2: Run tests and verify failure**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.NormalizationTests -v
```

Expected: import/attribute failures.

- [ ] **Step 3: Implement normalization**

Expose a frozen `NormalizedLandmarks` result containing `valid`, `origin`,
`basis`, `scale`, `points`, and `mirrored`. Implement:

```python
def palm_center(points: np.ndarray) -> np.ndarray: ...
def normalize_landmarks(points: np.ndarray, handedness: str | None = None) -> NormalizedLandmarks: ...
```

Use the approved frame: wrist origin, `index_mcp - pinky_mcp` x-axis,
orthogonalized `middle_mcp - wrist` y-axis, cross-product z-axis, and
`distance(index_mcp, pinky_mcp)` scale. Return invalid rather than inventing a
frame when any vector is non-finite, too small, or linearly dependent. Keep raw
coordinates unchanged. Apply canonical mirroring only to the normalized pose
when handedness is explicit and record `mirrored=True`.

- [ ] **Step 4: Run normalization tests and commit**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.NormalizationTests -v
git add lib/landmark_features/normalization.py tests/test_landmark_features.py
git commit -m "feat: add scale and hand-local landmark normalization"
```

## Task 4: Add per-hand temporal state and motion derivatives

**Files:**
- Create: `lib/landmark_features/temporal.py`
- Modify: `tests/test_landmark_features.py`

- [ ] **Step 1: Add failing temporal tests**

Cover:

```python
def test_velocity_uses_timestamp_delta(self):
    buffer = TemporalBuffer(max_length=20, max_gap_s=0.2)
    buffer.append(timestamp=0.0, palm_world=np.array([0., 0., 0.]), curl=0.2)
    motion = buffer.append(timestamp=0.1, palm_world=np.array([10., 0., 0.]), curl=0.4)
    self.assertAlmostEqual(motion.world_velocity[0], 100.0)
    self.assertAlmostEqual(motion.curl_velocity, 2.0)

def test_reset_prevents_cross_segment_derivative(self):
    buffer = TemporalBuffer(max_length=20, max_gap_s=0.2)
    buffer.append(timestamp=0.0, palm_world=np.zeros(3), curl=0.0)
    buffer.reset("recovery_started")
    motion = buffer.append(timestamp=10.0, palm_world=np.ones(3), curl=1.0)
    self.assertFalse(motion.derivative_valid)
    self.assertEqual(motion.segment_id, 1)

def test_two_hand_buffers_are_independent(self):
    history = MultiHandTemporalState(hand_ids=(0, 1))
    history.append(0, timestamp=0.0, palm_world=np.zeros(3), curl=0.0)
    history.append(1, timestamp=0.0, palm_world=np.zeros(3), curl=0.0)
    history.append(0, timestamp=0.1, palm_world=np.array([10., 0., 0.]), curl=0.0)
    history.append(1, timestamp=0.1, palm_world=np.array([-5., 0., 0.]), curl=0.0)
    self.assertGreater(history.motion(0).world_velocity[0], 0.0)
    self.assertLess(history.motion(1).world_velocity[0], 0.0)
```

- [ ] **Step 2: Run tests and verify failure**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.TemporalTests -v
```

Expected: import failure for `temporal`.

- [ ] **Step 3: Implement temporal state**

Expose `TemporalBuffer` and `MultiHandTemporalState`. A buffer must:

- keep at most 20 samples by default;
- reject non-increasing timestamps;
- reset on explicit recovery/gap/identity reasons;
- increment `segment_id` on reset;
- mark the first sample in a segment as derivative-invalid;
- reject derivatives when `dt > max_gap_s`;
- never interpolate missing samples.

Expose motion values in world coordinates and scalar curl velocity. Keep image
motion support as an optional input of shape `(2,)`; do not mirror it.

- [ ] **Step 4: Run temporal tests and commit**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.TemporalTests -v
git add lib/landmark_features/temporal.py tests/test_landmark_features.py
git commit -m "feat: add per-hand temporal feature state"
```

## Task 5: Implement static and dynamic feature extraction

**Files:**
- Create: `lib/landmark_features/feature_extractor.py`
- Modify: `tests/test_landmark_features.py`

- [ ] **Step 1: Add failing feature tests**

Use a deterministic synthetic hand and assert:

```python
def make_hand(*, scale=1.0, translation=0.0):
    points = make_non_degenerate_hand() * scale
    points += np.array([translation, 0.0, 0.0])
    return points


def valid_sample(points, timestamp, hand_id=0):
    return HandSample(
        frame_index=round(timestamp * 10),
        timestamp=timestamp,
        timestamp_source="test",
        hand_id=hand_id,
        handedness=None,
        handedness_source="unknown",
        landmarks_world_mm=points,
        projected_landmarks=None,
        coordinate_frame="umetrack_world",
        coordinate_units="mm",
        tracked=True,
        lifecycle="tracking",
        pose_health_reason="ok",
        suspect=False,
        valid=True,
        reset_reason=None,
    )


def test_static_features_are_scale_invariant(self):
    extractor = FeatureExtractor()
    first = extractor.process(valid_sample(make_hand(scale=1.0), 0.0))
    extractor.reset(0, "test")
    second = extractor.process(valid_sample(make_hand(scale=2.0), 0.0))
    self.assertAlmostEqual(first.pose["index_curl"], second.pose["index_curl"])
    self.assertAlmostEqual(first.pose["thumb_index_distance"],
                           second.pose["thumb_index_distance"])

def test_motion_features_are_separate_from_local_pose(self):
    extractor = FeatureExtractor()
    extractor.process(valid_sample(make_hand(translation=0.0), 0.0))
    result = extractor.process(valid_sample(make_hand(translation=10.0), 0.1))
    self.assertGreater(result.motion["palm_velocity_world_x"], 0.0)
    self.assertTrue(np.all(np.isfinite(result.normalized_landmarks)))

def test_invalid_sample_resets_only_its_hand(self):
    extractor = FeatureExtractor()
    extractor.process(valid_sample(make_hand(), 0.0, hand_id=0))
    extractor.process(valid_sample(make_hand(), 0.0, hand_id=1))
    extractor.process(valid_sample(make_hand(translation=10.0), 0.1, hand_id=1))
    invalid = dataclasses.replace(
        valid_sample(make_hand(), 0.2, hand_id=0),
        landmarks_world_mm=None,
        tracked=False,
        lifecycle="recovering",
        pose_health_reason="recovery_started",
        suspect=True,
        valid=False,
        reset_reason="recovery_started",
    )
    extractor.process(invalid)
    result = extractor.process(valid_sample(make_hand(translation=20.0), 0.2, hand_id=1))
    self.assertTrue(result.motion["derivative_valid"])
```

- [ ] **Step 2: Run tests and verify failure**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.FeatureExtractorTests -v
```

Expected: import failure for `feature_extractor`.

- [ ] **Step 3: Implement the extractor interface**

Expose:

```python
class FeatureExtractor:
    def __init__(self, *, max_gap_s=0.2, buffer_length=20): ...
    def process(self, sample: HandSample) -> FrameFeatures: ...
    def reset(self, hand_id: int, reason: str) -> None: ...
```

For each valid sample:

1. Preserve raw world landmarks and metadata.
2. Compute palm center, local normalized landmarks, scale, and local basis.
3. Compute thumb local direction and extension.
4. Compute each finger curl as:

   ```text
   curl = clip(1 - distance(finger_tip, finger_mcp)
                   / polyline_length(mcp, pip, dip, tip), 0, 1)
   ```

5. Compute normalized thumb-index tip distance.
6. Use `MultiHandTemporalState` for world palm displacement/velocity and
   index-curl velocity.
7. If projected landmarks exist, compute image-plane palm displacement and
   velocity separately; otherwise emit them as unavailable, not zero.
8. Return `FrameFeatures` with `feature_version="v1"`, `segment_id`, and
   derivative validity.

For invalid samples, preserve metadata and raw values if present, emit null or
empty derived feature fields as defined by the writer, and reset only the
affected hand's temporal state.

- [ ] **Step 4: Run feature tests and commit**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.FeatureExtractorTests -v
git add lib/landmark_features/feature_extractor.py tests/test_landmark_features.py
git commit -m "feat: extract normalized pose and motion features"
```

## Task 6: Serialize JSONL/CSV and add the offline CLI

**Files:**
- Create: `lib/landmark_features/writers.py`
- Create: `tools/extract_landmark_features.py`
- Modify: `tests/test_landmark_features.py`

- [ ] **Step 1: Add failing writer and CLI tests**

Test that:

```python
def test_jsonl_writer_preserves_arrays_and_metadata(self):
    write_feature_jsonl(path, [result])
    record = json.loads(path.read_text().splitlines()[0])
    self.assertEqual(record["feature_version"], "v1")
    self.assertEqual(len(record["raw_landmarks_world_mm"]), 21)
    self.assertIn("timestamp_source", record)

def test_csv_writer_contains_scalar_columns_only(self):
    write_feature_csv(path, [result])
    row = next(csv.DictReader(path.open()))
    self.assertIn("palm_velocity_world_x", row)
    self.assertNotIn("raw_landmarks_world_mm", row)

def test_cli_requires_fps_for_current_jsonl(self):
    # Run the CLI through subprocess with an input record that has no timestamp
    # and no --fps. Assert a non-zero exit and an error containing "fps".
```

- [ ] **Step 2: Run tests and verify failure**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.WriterTests tests.test_landmark_features.CliTests -v
```

Expected: import or executable-not-found failures.

- [ ] **Step 3: Implement deterministic writers**

Implement:

```python
@dataclass(frozen=True)
class Summary:
    total: int
    valid: int
    invalid: int
    resets: int


def write_feature_jsonl(path: str | Path, results: Iterable[FrameFeatures]) -> Summary: ...
def write_feature_csv(path: str | Path, results: Iterable[FrameFeatures]) -> Summary: ...
```

JSONL must serialize NumPy scalars/arrays to native JSON types with
`allow_nan=False`. CSV must use a stable header containing metadata and all V1
scalar pose/motion fields. Array fields remain JSONL-only. Both writers return
counts for total, valid, invalid, and reset samples.

- [ ] **Step 4: Implement the CLI**

The CLI must expose:

```text
--input PATH
--output-jsonl PATH
--output-csv PATH
--fps FLOAT
--handedness-map TEXT
--max-gap-s FLOAT (default 0.2)
--buffer-length INT (default 20)
```

It must parse the input with `iter_hand_samples`, process samples in order,
write both artifacts, and print a concise summary. It must never open a camera,
load YOLO weights, initialize UmeTrack, or create a GUI.

- [ ] **Step 5: Run writer/CLI tests and commit**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features.WriterTests tests.test_landmark_features.CliTests -v
git add lib/landmark_features/writers.py tools/extract_landmark_features.py tests/test_landmark_features.py
git commit -m "feat: add landmark feature JSONL CSV writers and CLI"
```

## Task 7: Add visualization and user documentation

**Files:**
- Create: `tools/visualize_landmark_features.py`
- Create: `docs/landmark-feature-extractor.md`
- Modify: `README.md`
- Modify: `tests/test_landmark_features.py` only if CLI help is tested

- [ ] **Step 1: Add a smoke test for CLI help**

Assert that:

```bash
conda run -n umetrack python tools/visualize_landmark_features.py --help
```

returns zero and lists `--input`, `--output`, and `--feature`.

- [ ] **Step 2: Implement the visualization CLI**

Read scalar CSV with the standard library `csv` module, select one hand and
one or more scalar features, and save a PNG using Matplotlib's non-interactive
backend. Support:

```text
--input PATH
--output PATH
--hand-id INT
--feature NAME (repeatable)
```

The tool must label invalid samples and segment boundaries rather than joining
them as continuous motion.

- [ ] **Step 3: Document the stable schema and formulas**

`docs/landmark-feature-extractor.md` must include:

- repository placement and module responsibilities;
- the current nested `diagnostics.hands` input path;
- timestamp source rules and the required `--fps` fallback;
- raw/world versus local normalized coordinates;
- all V1 scalar formulas and `feature_version`;
- invalid/recovery/temporal segment behavior;
- exact extraction and visualization commands;
- examples of interpreting thumbs-up, swipe, and click feature plots;
- a statement that output is feature data, not classifier results.

Add a short README section linking to this document and the extraction command.

- [ ] **Step 4: Run documentation/tool smoke tests and commit**

```bash
conda run -n umetrack python tools/extract_landmark_features.py --help
conda run -n umetrack python tools/visualize_landmark_features.py --help
git diff --check
git add tools/visualize_landmark_features.py docs/landmark-feature-extractor.md README.md tests/test_landmark_features.py
git commit -m "docs: document landmark feature extraction workflow"
```

## Task 8: Validate against an existing tracking JSONL and perform final review

**Files:**
- No production files unless a test exposes a defect.
- Generated artifacts should be written outside the repository, for example
  `/private/tmp/landmark-feature-validation/`.

- [ ] **Step 1: Locate a representative JSONL without changing source data**

Use a read-only search under the project and choose an existing tracking or
replay JSONL that contains `diagnostics.hands`. If none exists, generate a
small synthetic JSONL in `/private/tmp/` from the test record builder; do not
commit recordings or logs.

- [ ] **Step 2: Run the end-to-end extraction twice**

```bash
mkdir -p /private/tmp/landmark-feature-validation/run1 /private/tmp/landmark-feature-validation/run2
conda run -n umetrack python tools/extract_landmark_features.py \
  --input /path/to/tracking.jsonl \
  --output-jsonl /private/tmp/landmark-feature-validation/run1/features.jsonl \
  --output-csv /private/tmp/landmark-feature-validation/run1/features.csv \
  --fps 30 \
  --handedness-map 0:left,1:right
conda run -n umetrack python tools/extract_landmark_features.py \
  --input /path/to/tracking.jsonl \
  --output-jsonl /private/tmp/landmark-feature-validation/run2/features.jsonl \
  --output-csv /private/tmp/landmark-feature-validation/run2/features.csv \
  --fps 30 \
  --handedness-map 0:left,1:right
```

Compare the two outputs byte-for-byte or with a deterministic JSON comparison.
Expected: identical output and a printed summary with total/valid/invalid and
reset counts.

- [ ] **Step 3: Run the focused and complete test suites**

```bash
conda run -n umetrack python -m unittest tests.test_landmark_features -v
conda run -n umetrack python -m unittest discover -s tests -p 'test_*.py'
git diff --check
```

Expected: the new suite and the existing repository suite pass; the extractor
does not require a connected T265.

- [ ] **Step 4: Review the final file boundary**

```bash
git status --short
git diff HEAD~7 --stat
git diff HEAD~7 -- lib/realtime lib/tracker run_yolo_obb_umetrack_realtime.py run_yolo_obb_umetrack_replay.py
```

Expected: no unintended modifications to existing tracking/runtime files and
no generated datasets, videos, models, caches, or private paths in the commit.

- [ ] **Step 5: Commit any final test-only correction**

If the previous steps expose a defect, add a focused regression test first,
make the minimal correction, rerun the complete suite, and commit with a
message that names the defect. If no defect is found, leave the clean commits
unchanged.

## Handoff criteria

The implementation is ready for realtime integration planning only when:

- existing nested JSONL is parsed without changing the tracker;
- raw landmarks and pose-health metadata are preserved;
- local pose features are translation/scale stable on synthetic tests;
- motion derivatives are per-hand and never cross reset boundaries;
- JSONL retains arrays while CSV contains stable scalar columns;
- repeated offline runs are deterministic;
- all focused and existing tests pass;
- README and the feature documentation provide copyable commands.

Realtime integration remains a separate plan after feature distributions have
been inspected and the V1 formulas are accepted.
