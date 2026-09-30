# Two-hand gesture inputs and training preparation

Status: implemented but deliberately not executed. No data preparation, gesture
inference, training or behavioural tests were run for this change. Only source
syntax and static review were checked. There are no new trained weights or
measured accuracy results.

## Both hands use one shared classifier

UmeTrack defines LEFT_HAND_INDEX=0 and RIGHT_HAND_INDEX=1. The existing gesture
adapter already loops over both slots. They use the same landmark indices,
mathematics, feature order and eventual learned model. Each slot has separate
confirmation state, so a missing hand does not clear the other hand's label.

```text
Accepted UmeTrack frame
    ├── slot 0 → validity → features → shared classifier → slot 0 confirmation
    └── slot 1 → validity → features → shared classifier → slot 1 confirmation
```

One frame can produce left=thumbs_up and right=thumbs_down, two thumbs_up results,
or one valid hand and one invalid hand. No additional left/right classifier is
needed for these independent gestures. Existing tracking/association owns
identity. A configured slot name is not visual verification and cannot repair
an identity swap. Call reset when tracking identity resets. Image position alone
does not establish handedness because hands can cross.

Export defaults to handedness unknown. After verifying your tracking setup,
`--slot-handedness umetrack` explicitly records 0=left, 1=right, with source
`configured_slot_map`. This metadata is not a model input.

A future gesture requiring both hands together needs a separate synchronized
pair-feature stage (relative positions, distances or motion). This implementation
supports independent static classification of both hands, not joint two-hand
actions or dynamic gesture sequences.

## Model input contract

`lib/landmark_features/vector.py` is the single input-vector definition for data
preparation and future learned-model deployment. It validates the feature version
and emits names, values, mode and vector version.

| Mode | Size | Exact ordering |
| --- | --- | --- |
| `geometry12` (default) | 12 | Four curls; four finger extension ratios; thumb angle (degrees); thumb-palm distance; thumb-index distance; thumb-up cosine |
| `coordinates64` | 64 | 21 local xyz landmarks flattened landmark-first, then thumb-up cosine |
| `combined75` | 75 | 63 local coordinate values followed by the 12 geometric values |

Finger order is index, middle, ring, pinky. Coordinates use the existing
wrist-origin palm frame, normalized by palm width. The direction cosine retains
up/down information lost during rotation normalization.

Start by comparing geometry12 against coordinates64. Coordinate inputs are not
automatically mirrored: train and evaluate with both hands. The vectors are
thumb-oriented; teammates may need more orientation or motion features for other
gestures and an updated shared schema version. No label, hand ID, participant,
frame number or rule prediction enters X. Geometry formulas remain unchanged.

## Changes in this stage

| File | Change and role |
| --- | --- |
| `lib/landmark_features/vector.py` | New: versioned 12/64/75-value inputs |
| `lib/gestures/thumbs.py` | Modified: input mode, optional slot mapping, per-hand model_input output |
| `tools/classify_thumb_gestures.py` | Modified: new input-mode/handedness flags; CSV metadata and JSONL vectors |
| `lib/gestures/dataset.py` | New: human annotation join, interval validation, split checks |
| `tools/prepare_gesture_dataset.py` | New: explicit dataset-building command |
| `dataset/gesture_annotations.template.csv` | New: empty human annotation template |
| `lib/gestures/training.py` | New: train-only normalization, SVM/MLP fitting, validation and artifact saving |
| `tools/train_gesture_model.py` | New: explicit model/device training command |
| `requirements-gesture-training.txt` | New: optional dependencies; nothing installed |
| `tests/test_gesture_training_pipeline.py` | New: vector, two-hand and dataset regression tests; not executed |
| `docs/thumb-gesture-classifier.md` | Modified: adds a follow-up note, preserving the user's existing text |
| `docs/gesture-model-training.md` | New: this guide and change summary |

## Human annotations and split policy

Copy the CSV template and fill these columns:

```text
recording_id,features_path,participant_id,session_id,hand_id,start_frame,end_frame,label,split
```

- features_path: per-hand feature JSONL from the classifier tool, relative to
  the annotation CSV or absolute. This is not raw tracking JSONL.
- hand_id: string 0 or 1. Annotate each hand separately in the same recording.
- start_frame/end_frame: inclusive source frame indices.
- label: human ground truth; initially thumbs_up, thumbs_down or other.
- split: train, validation or test, assigned before training.
- recording/person/session IDs: consistent across all rows. A recording belongs
  to one participant and one session.

Example only (replace with real labelled files and intervals):

```csv
recording_id,features_path,participant_id,session_id,hand_id,start_frame,end_frame,label,split
clip01,features/clip01.jsonl,P01,S01,0,10,50,thumbs_up,train
clip01,features/clip01.jsonl,P01,S01,1,10,50,thumbs_down,train
```

The two rows label simultaneous hands independently. Add other gestures and
transition intervals as appropriate other examples. Invalid tracking is filtered
out rather than learned as a class. The rule's raw_label is never ground truth.

By default each participant must occur in exactly one split. The optional
`--group-by session_id` isolates participant/session pairs instead, which does
not measure unseen-person generalization. Both hand streams from a recording
always stay together. Do not randomly split neighbouring frames.

The builder rejects overlapping intervals for the same hand, duplicate frame/hand
rows, empty annotations, missing class coverage, mixed coordinate/up conventions,
and intervals with no valid matching samples. Invalid tracking rows are counted
and skipped. Every class, including other, must have valid samples in all three
splits. Use consistent IDs even when copying or re-exporting recordings.

Use one coordinate frame/up convention per dataset. Physical up in a moving AR
system requires a consistent gravity-aligned frame before export; a fixed camera
up vector does not estimate gravity.

## Commands for later (not executed)

Run from the repository root after collecting real recordings and annotations:

```powershell
python tools/classify_thumb_gestures.py --input tracking.jsonl --output-jsonl features.jsonl --output-csv features.csv --fps 30 --up 0 -1 0 --coordinate-frame left_camera --slot-handedness umetrack --input-mode geometry12

python tools/prepare_gesture_dataset.py --annotations annotations.csv --output-dir gesture_data_v1 --input-mode geometry12

python tools/train_gesture_model.py --dataset gesture_data_v1 --output-dir gesture_svm_v1 --model svm

python tools/train_gesture_model.py --dataset gesture_data_v1 --output-dir gesture_mlp_v1 --model mlp --device cpu
```

The FPS and up vector are examples for the assumed native camera frame: verify
them for your recording. Explicit timestamp fields are preferable when available.
The builder can recompute another input mode from retained features using the
same vector function. Both hands remain separate examples with shared model weights.

Use new dataset/model output directories for each experiment; existing directories
are rejected. Dataset output is dataset.npz, metadata.json and a copy of the
human annotations.csv. Unannotated frames do not become training samples.

## Model behaviour and artifacts

Both candidates fit StandardScaler on training samples only. Validation/test data
use saved training statistics. The loader rechecks dimensions, names, versions,
class coverage and group separation before fitting.

- SVM: RBF, balanced class weights, gamma=scale, C=1 initially. Change C with
  --svm-c. CPU only. Saves model and scaler together in model.joblib.
- MLP: input→32→16→K, ReLU hidden layers, weighted cross-entropy, Adam and
  minibatches. Uses validation macro-F1 for early stopping/checkpoint selection.
  Saves the best state dictionary in weights.pt. With 12 inputs and 3 classes
  it has 995 trainable parameters. Explicit --device cuda enables a CUDA runtime.
- Both: model.json records schema, class order, dataset context, normalization,
  settings and package versions. metrics.json contains validation accuracy,
  macro-F1, confusion matrix and per-class/per-handedness results.
- Test evaluation is disabled unless --evaluate-test is explicitly supplied.
  Only use it after model/settings are fixed; test-driven tuning invalidates
  the held-out evaluation.

Class count comes from your human labels. More static gesture classes are allowed,
but check whether these features describe them adequately. Longer recordings
contribute more frame samples: balance durations and subjects, then add clip-level
evaluation. MLP seed defaults to 42, but hardware/library changes can affect exact
results. There is no measured accuracy or latency yet.

The offline export tool uses mathematical rules and exports model inputs. The
shared realtime registry now also uses those rules through ThumbsRecognizer.
Loading trained weights into that recognizer is a later step; no trained model
is loaded by this integration. Never substitute the engine's rotation-preserving
normalized array for the palm-local coordinates used in our versioned vectors.

## Colab later

Transfer the code and prepared dataset to Colab. Install the optional requirements
in that environment, use an appropriate PyTorch build, and invoke the same MLP
script with --device cuda in an available GPU runtime. Use CPU for the SVM.
Keep datasets and artifacts in persistent storage between sessions. No account
connection, package installation, Colab job or paid compute was started here.

Official API references used:

- [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [PyTorch state dictionary saving](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

## Validation status

Only source syntax and static review were checked in this stage, respecting the
request not to run the pipeline. The earlier 16 passing tests describe the prior
implementation, not the newly modified version. New regression tests are prepared
but unexecuted. When execution is approved, run:

```powershell
python -m unittest discover -s tests -p test_thumb_gestures.py -v
python -m unittest discover -s tests -p test_gesture_training_pipeline.py -v
```

These tests do not fit models. The training scripts still need an execution check
and real-data evaluation before they are considered validated.
