# Team README: dataset collection, gesture mathematics and model training

This guide is for the four-person FYP team using **T265 stereo images → YOLO hand
ROI → UmeTrack → gesture classification → AR**. It describes work to carry out
later; creating this document does not start recording, inference or training.

## 1. What we are collecting

Our final classifier learns from **one hand's coordinates/features and a human
gesture label**. Images/video are the source and annotation reference, not the
input to the small gesture classifier.

There are two valid collection routes:

| Route | What we save first | When coordinates are extracted |
| --- | --- | --- |
| A — collect from the working live system (recommended pilot) | Tracking JSONL containing UmeTrack coordinates; a reference recording if available | During live tracking |
| B — raw stereo recording, then replay | Synchronized raw left-camera/right-camera videos and their calibration | Later, by the YOLO/UmeTrack video replay command |

**Tracking JSONL already contains coordinates.** The offline gesture tool extracts
mathematical features from those coordinates; it does not recover coordinates
from arbitrary video. The dataset builder then joins features to human labels.

Left/right camera streams refer to two cameras, not to the two human hands. Both
hands may appear in each camera image. A landmark-overlay screen recording can
help us review labels, but should not replace the raw stereo streams in Route B.

## 2. Overall architecture

```mermaid
flowchart TD
    P[Team protocol: gestures, participants, up reference and split plan]
    P --> A[Route A: perform gestures in live T265 setup]
    P --> B[Route B: save synchronized raw stereo videos and calibration]
    A --> LIVE[Live YOLO ROI and UmeTrack tracking]
    B --> REPLAY[Offline YOLO ROI and UmeTrack replay]
    LIVE --> RAW[Tracking JSONL: frame IDs, two hand slots, 21 x 3 coordinates, health]
    REPLAY --> RAW
    A -. Reference recording and collection notes .-> REVIEW[Human annotation and second-person review]
    REPLAY -. Annotated replay video .-> REVIEW
    RAW --> VALID[Per-hand tracking validity checks]
    VALID -->|Valid| MATH[Angles, curls, normalized distances, coordinates and direction]
    VALID -->|Invalid| SKIP[Retain invalid status; exclude from training]
    MATH --> FEATURES[Per-hand feature JSONL and scalar CSV]
    MATH --> RULES[Rule baseline: shape gates and up/down cosine]
    REVIEW --> LABELS[Annotation CSV: hand, frame interval, gesture, person, session, split]
    FEATURES --> JOIN[Dataset preparation: join human labels to valid features]
    LABELS --> JOIN
    JOIN --> SPLIT[Check train / validation / test isolation]
    SPLIT --> TRAIN[Train: fit scaler, then SVM or small MLP]
    SPLIT --> VAL[Validation: select settings and MLP checkpoint]
    TRAIN --> VAL
    VAL --> FIX[Freeze model, input schema and preprocessing]
    FIX --> TEST[Final held-out test evaluation]
    RULES -. Compare against human labels .-> TEST
    TEST --> SAVE[Save weights, scaler, class order, schema and metrics]
    SAVE -. Future deployment integration .-> AR[Shared model per hand, temporal confirmation, AR action]
```

Solid paths represent the intended data flow, not proof that every capture or
deployment connection is automated. Raw stereo video capture, frame-aligned
annotation UI, automatic baseline comparison, and learned-model AR integration
are not all implemented by the new gesture tools. See Section 12 for the boundary.

## 3. How the four of us collaborate

Assign these responsibility roles initially, then rotate during collection so
everyone contributes recordings and understands the process.

| Member | Primary responsibility | Deliverable |
| --- | --- | --- |
| Member 1 (you) | Thumb gesture definitions, examples and ambiguous-case decisions | Written thumbs-up/down/other definitions and reviewed thumb labels |
| Member 2 | Capture setup, calibration, camera orientation and recording inventory | Consistent recordings and per-session metadata |
| Member 3 | Annotation coordination and quality review | Per-hand interval labels, checked by another member |
| Member 4 | Dataset merge, split checks and experiment tracking | Versioned dataset and comparable training/validation reports |

**All four members should perform all gestures in the agreed vocabulary.**
Splitting development by gesture does not mean each gesture should be recorded
by only one person. Otherwise gesture identity becomes confounded with person.

For each capture session, one member performs, another operates the system, and
another reviews the capture/labels. The remaining member can check completeness
or prepare the next session. Resolve ambiguous labels together before freezing
the dataset. Never overwrite another member's raw recording.

## 4. Agree these conventions before collecting

1. **Gesture vocabulary.** Start this experiment with `thumbs_up`, `thumbs_down`,
   and `other`. A valid target has the thumb extended, other fingers curled, and
   the intended up/down direction. Keep written examples of acceptable variation.
2. **Up reference.** Decide camera/screen-relative up or physical world up. The
   factory pipeline's world is anchored to the left camera, not gravity. For a
   camera-relative pilot keep the camera mounting/orientation consistent. Do not
   combine moving-headset world-up labels with an uncorrected fixed camera-up vector.
3. **Hand identity.** UmeTrack convention is slot 0=left, slot 1=right. Verify the
   preview's L/0 and R/1 assignment by raising one hand at a time. Do not infer
   handedness from image position. Record identity problems for review.
4. **One shared input version.** Use the same code revision, geometry formulas,
   model weights, coordinate units and chosen feature schema across members.
5. **One ID scheme.** Use participant IDs P01–P04, session IDs S01/S02, and unique
   recording IDs such as `P01_S01_C001`. A participant keeps the same ID everywhere.
6. **Privacy and storage.** Obtain participants' agreement to record and use their
   data. Store recordings in the team's agreed location using pseudonymous IDs.

For other teammates' gestures, agree additional class names and needed features
before expanding the dataset. The current 12-value input is designed for thumbs;
dynamic or relational two-hand gestures need additional features and labels.

## 5. Collect a useful pilot

Suggested starting exercise, **not a guarantee of sufficient training data**:

| Dimension | Pilot coverage |
| --- | --- |
| People | All four members |
| Sessions | Two separate sessions per person |
| Target gestures | Up and down, each performed with each hand |
| Repetitions | Five separate repetitions per gesture per hand per session |
| Stable hold | Roughly 2–3 seconds, with release/repositioning between repetitions |
| Other examples | Fist, palm, pointing, sideways thumb, relaxed hand, pinches and transitions |
| Variation | Several comfortable positions, distances and viewing angles; realistic lighting |
| Two visible hands | Some same-gesture and different-gesture combinations |

For the two target gestures, this gives 160 holds across four people and two
sessions, plus separately collected other examples. Do not treat all frames of
one hold as independent evidence of generalization. Diversity matters more than
recording thousands of nearly identical frames.

Keep durations reasonably balanced. Longer clips contribute more samples in the
current frame-based trainer. Include challenging but usable views and record
tracking failures rather than selecting only perfect detections.

**Do not record only examples that the rule classifier recognizes correctly.**
Human labels define truth. A tracked thumbs-up pose that the rule calls other
is still a useful thumbs-up training example. Invalid tracking is different:
keep its status in source data, but the builder will exclude it from training.

## 6. Capture procedure

### Before each session

- Use the already-working tracking environment and actual device calibration.
- Verify left/right hand identity, camera orientation and the agreed up reference.
- Assign participant/session/recording IDs before recording.
- Note device/calibration file, code revision, model files, timing information,
  collection operator and intended gesture sequence in a session log.
- Do one short practice recording and check that the files are readable before
  collecting many clips. New gesture code still needs runtime verification.

### Route A: save coordinates directly

Use the normal working live preview command with `--json-output`. Save its stdout
as **UTF-8 JSONL**, keeping diagnostics/log text outside that file. The repository's
existing option prints records; it is not an interactive gesture-labelled recorder.
Keep clips short, use unique output names, and exit using Q/Esc as usual.

The frame records contain accepted landmarks, source frame indices and health
metadata. If possible, save a reference recording with enough synchronization
information to identify those exact frame indices during annotation. An unrelated
screen video timestamp is not automatically a tracking frame index.

The current JSONL does not guarantee measured capture timestamps. Do not silently
assume a 30 FPS camera setting equals processed tracking FPS. Use actual timestamp
fields when available; otherwise record the explicit timing approximation used.
Approximate FPS affects temporal confirmation. Static features and frame-index
annotation do not require pretending that timing is exact.

### Route B: raw video before coordinate extraction

Save synchronized native 848×800 raw left-camera and right-camera videos plus
calibration from the actual compatible device. Keep both streams time-aligned;
do not edit/drop frames independently or substitute an annotated preview video.

Later, invoke the existing YOLO video replay tool. It produces a side-by-side replay
video and tracking JSONL. In the current code, replay draws optional YOLO boxes
with --show-yolo-boxes, not a landmark skeleton. Use their frame correspondence for interval annotation.
Verify that correspondence rather than assuming it for externally edited videos.

The repository also contains `tools/record_stereo_npy.py`, which saves raw arrays,
timestamps and calibration. Its existing NPY replay script uses the older realtime
pipeline, so it is **not a documented drop-in replacement for the YOLO video replay
and its JSONL contract**. Choose Route A for the initial pilot unless you already
have a verified synchronized-video capture workflow. No new recorder is supplied
by this README.

## 7. File organization and handoff

Use a shared folder with this logical organization. Keep large/private recordings
out of source-control commits unless the team has explicitly chosen otherwise.

```text
team_dataset_v1/
  protocol.md
  session_log.csv
  annotations.csv
  raw/
    P01_S01_C001/
      calibration.json
      left.mp4             # Route B, if recorded
      right.mp4            # Route B, if recorded
      reference.mp4        # Optional review recording
  tracking/
    P01_S01_C001.jsonl
  features/
    P01_S01_C001.jsonl
    P01_S01_C001.csv
  reviews/
    P01_S01_C001.md
```

Each member hands off the recording IDs, raw/tracking files, session metadata,
draft labels, and known quality issues. A second member checks labels against
the reference before Member 4 merges them into the master annotation file.

Suggested session-log columns: participant_id, session_id, recording_id,
capture_route, calibration_path, code_revision, model_version, coordinate_frame,
up_reference, timing_source, operator, reviewer, review_status, notes.
This log is separate from the strict annotation CSV schema consumed by the tool.

## 8. Annotate the two hands independently

Copy `dataset/gesture_annotations.template.csv` into the shared dataset folder.
Its required columns are:

```text
recording_id,features_path,participant_id,session_id,hand_id,start_frame,end_frame,label,split
```

Frame intervals are **inclusive**. Paths point to **feature JSONL**, not raw video
or raw tracking JSONL, and are relative to the annotation CSV unless absolute.
Use labels observed in the reference, not labels inferred from filenames alone.

Example only; replace the frame boundaries with reviewed values:

```csv
recording_id,features_path,participant_id,session_id,hand_id,start_frame,end_frame,label,split
P01_S01_C001,features/P01_S01_C001.jsonl,P01,S01,0,30,90,thumbs_up,train
P01_S01_C001,features/P01_S01_C001.jsonl,P01,S01,1,30,90,thumbs_down,train
P01_S01_C001,features/P01_S01_C001.jsonl,P01,S01,0,100,130,other,train
```

Different hands may have different labels at the same frame. The same hand cannot
have overlapping annotation intervals. Uncertain frames may remain unannotated
until reviewed. Absence of a hand is invalid tracking, not an other-pose example.
Do not assign `invalid` as a training class. Record intentional transitions as
other where that matches the team's operational definition.

## 9. Split by people before training

For the four-person pilot, a simple fixed split is:

| Participant | Split |
| --- | --- |
| P01 | train |
| P02 | train |
| P03 | validation |
| P04 | test |

These participant roles are independent of team responsibility roles. Every
participant must demonstrate every class, including other, with both hands.
All of one person's recordings, sessions and both hands stay in the same split.
Do not move a difficult test clip into training or tune on test performance.

Use validation to compare settings and choose the candidate. Evaluate test once
after the model/settings are fixed. With only one validation and one test person,
results are a pilot rather than strong evidence of broad generalization. Add
more participants later while preserving split independence.

The builder enforces person isolation by default. It also requires valid examples
of every class in each split, consistent recording metadata, and compatible
coordinate/up conventions. A session-based split is an explicit alternative,
but it measures a different generalization question.

## 10. Mathematics and model inputs

```mermaid
flowchart LR
    H[One valid hand: 21 x 3 world landmarks] --> G[Shared geometric calculations]
    G --> A[Four finger curls and extension ratios]
    G --> T[Thumb angle and normalized distances]
    G --> C[63 palm-local normalized coordinates]
    H --> D[Thumb direction dotted with agreed up vector]
    A --> V[Versioned model input]
    T --> V
    C --> V
    D --> V
    V --> R[Rule baseline or learned classifier]
    R --> S[Per-hand temporal confirmation]
```

The diagram shows available features; each input mode selects a specific subset:

- **geometry12:** four curls + four extension ratios + thumb angle + two thumb
  distances + thumb-up cosine.
- **coordinates64:** 63 normalized coordinate values + thumb-up cosine.
- **combined75:** 63 normalized coordinate values + the 12 geometry values.

The shared calculations use UmeTrack ordering (thumb tip 0, wrist 5, palm 20).
They calculate interior joint angles, finger bending, straightness ratios,
palm-width-normalized distances, and a wrist-origin palm coordinate frame.
The up cosine is retained separately because local rotation normalization would
otherwise remove the distinction between up and down.

Both hands use these same formulas. Slot/handedness/person IDs are metadata, not
model inputs. Coordinate modes are not automatically mirrored: examples from
both hands must be present. Use the same input definition in training and future
deployment, including feature order, geometry version and normalization.

Core mathematical operations (p_i is landmark i; unit(v)=v/length(v)):

```text
Angle at b:
  theta(a,b,c) = acos(clip(dot(unit(a-b), unit(c-b)), -1, 1))

Finger chain a,b,c,t:
  curl = 1 - (theta(p_a,p_b,p_c) + theta(p_b,p_c,p_t)) / (2*pi)
  extension = length(p_t-p_a) /
              (length(p_b-p_a) + length(p_c-p_b) + length(p_t-p_c))

Palm width = length(p_8-p_17)
Palm centroid = mean(p_5,p_8,p_11,p_14,p_17)
Thumb angle = theta(p_6,p_7,p_0)
Thumb-palm distance = length(p_0-palm_centroid) / palm_width
Thumb-index distance = length(p_0-p_1) / palm_width
Thumb-up cosine q = dot(unit(p_0-p_6), unit(up_vector))
```

The rule baseline checks four curled fingers, thumb straightness and separation,
then uses q >= 0.70 for up or q <= -0.70 for down; the shape must pass first.
These thresholds are provisional. A trained SVM/MLP instead learns its decision
from the selected feature vector and human labels. Do not gate training examples
on whether they satisfy the rule baseline. Both approaches can later use temporal
confirmation after their per-frame predictions.

## 11. Commands to run later

These examples use repository-relative paths so teammates can use different
computers. Run them from the repository root. Create recording/tracking/features
parent folders first; dataset/model destination directories must not already exist.
Replace paths, calibration, frame rate and up vector with verified session values.
No commands below were executed while writing this README.

### Optional Route B coordinate extraction

```powershell
python run_yolo_obb_umetrack_replay.py --left-video team_dataset_v1/raw/P01_S01_C001/left.mp4 --right-video team_dataset_v1/raw/P01_S01_C001/right.mp4 --calibration team_dataset_v1/raw/P01_S01_C001/calibration.json --model models/best_v4.pt --output team_dataset_v1/raw/P01_S01_C001/replay.mp4 --json-output team_dataset_v1/tracking/P01_S01_C001.jsonl
```

Skip that step if Route A already produced tracking JSONL.

### Extract mathematics and export features for each recording

```powershell
python tools/classify_thumb_gestures.py --input team_dataset_v1/tracking/P01_S01_C001.jsonl --output-jsonl team_dataset_v1/features/P01_S01_C001.jsonl --output-csv team_dataset_v1/features/P01_S01_C001.csv --fps 30 --up 0 -1 0 --coordinate-frame left_camera --slot-handedness umetrack --input-mode geometry12
```

Here 30 FPS and (0,-1,0) are examples, not measured facts about your recording.
Use `--timestamp-key FIELD_NAME` instead of `--fps` if the tracking record has a
verified top-level seconds field. The tool also emits rule predictions, which
must not become annotation labels automatically.

### Merge reviewed annotations into a dataset

```powershell
python tools/prepare_gesture_dataset.py --annotations team_dataset_v1/annotations.csv --output-dir gesture_data_v1 --input-mode geometry12
```

This creates dataset.npz, metadata.json and a copy of the human annotations. Use
a new output directory for each dataset version. To compare coordinate inputs,
prepare another version with `--input-mode coordinates64` and a different output
directory, using the same human labels and split membership.

### Train and validate candidates

```powershell
python tools/train_gesture_model.py --dataset gesture_data_v1 --output-dir gesture_svm_v1 --model svm
python tools/train_gesture_model.py --dataset gesture_data_v1 --output-dir gesture_mlp_v1 --model mlp --device cpu
```

Install optional training dependencies in a suitable separate training environment
when ready. The MLP additionally requires PyTorch. In a Colab GPU runtime, use
`--device cuda` for the MLP; this scikit-learn SVM uses CPU. Keep model artifacts
and datasets in persistent storage between Colab sessions.

StandardScaler is fitted on train only. The MLP uses validation macro-F1 to choose
its checkpoint. Both candidates produce model metadata and validation metrics.
Test reporting requires the explicit `--evaluate-test` flag, used only after
settings are fixed. Never use test results repeatedly to tune parameters.

```mermaid
flowchart LR
    TR[Train people] --> FIT[Fit scaler and model]
    FIT --> SAVED[Save model and training scaler]
    VA[Validation people] --> SELECT[Choose settings and checkpoint]
    FIT --> SELECT
    SELECT --> FREEZE[Freeze experiment]
    TE[Test people] --> FINAL[Final evaluation]
    FREEZE --> FINAL
    FINAL --> REPORT[Metrics and limitations]
```

Keep each experiment's dataset version, split plan, feature mode, code revision,
settings, model files and metrics together. Compare validation macro-F1 and
per-class failures first, then assess model size and latency on the deployment
device. No training speed, accuracy or latency has been measured yet.

## 12. What is automated and what remains manual

| Stage | Current status |
| --- | --- |
| Live hand ROI and landmark preview | Existing system; new gesture files do not replace it |
| Live tracking JSONL output | Existing `--json-output`; clean file capture is the operator's responsibility |
| Synchronized stereo-video capture | Use a verified recording workflow; not added by the gesture tools |
| YOLO stereo-video replay into coordinates | Existing replay entrypoint |
| Feature extraction and rule baseline | Implemented; shared realtime engine now registers ThumbsRecognizer; runtime verification remains pending |
| Human labels and reference synchronization | Manual; no annotation UI or prompted recorder added |
| Dataset preparation and split checks | Implemented, not yet executed |
| SVM/MLP training and reports | Implemented, not yet executed |
| New two-hand/vector/dataset tests | Written, not yet executed |
| Rule-vs-learned comparison report | Compare manually; not yet automated in the trainer |
| Learned model in live preview/AR | Future integration after validation |

Before collection at scale, run the prepared tests and a small end-to-end pilot
when the team is ready to execute. The prior 16 passing tests apply to the earlier
implementation; they do not establish that the new training pipeline has run.

## 13. Dataset handoff checklist

- [ ] Same gesture definitions, coordinate/up reference and code version agreed.
- [ ] Every person contributes every class and both hands.
- [ ] Participant/session/recording IDs are unique and consistent.
- [ ] Source recordings and calibration are preserved when available.
- [ ] Tracking JSONL is clean UTF-8, with valid frame IDs and health metadata.
- [ ] Annotation intervals were checked by a second member against the reference.
- [ ] Rule mistakes were not used to discard valid human-labelled poses.
- [ ] Other examples include realistic competing poses and transitions.
- [ ] No person or recording crosses the default dataset splits.
- [ ] Every class has valid samples in train, validation and test.
- [ ] Dataset version and experiment configuration are recorded.
- [ ] Test evaluation is reserved until model/settings are fixed.

Realtime integration now follows TrackingAdapter ? GestureEngine ? per-hand
ThumbsRecognizer ? static states. The recognizer reuses the same raw-landmark
geometry and rules as offline export; training still uses human labels. Default
up is camera -Y, and the current model default is pipeline2. Use
`--show-yolo-boxes` to show ROI boxes and `--gestures --json-output` for gesture
results; gesture text is not drawn in the preview.

Related repository guides: `docs/gesture-model-training.md` for the code changes
and schema; `docs/thumb-gesture-classifier.md` for the earlier implementation
summary. This README adds team workflow documentation only.
