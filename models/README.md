# Bundled YOLO model

This directory contains the selected project-trained YOLO OBB artifact:

- `pipeline2.pt` — 5,984,668 bytes
- SHA-256: `c727234d0be3f1399569e4f9d7e5d9642175d3d55d463c1fe06a2ed0c6d47943`
- Ultralytics metadata: `task=obb`; class names `0=left_hand`, `1=right_hand`
- Embedded model/framework license: `AGPL-3.0`; see [Ultralytics licensing](https://ultralytics.com/license)

The complete local license text is [LICENSE-AGPL-3.0.txt](LICENSE-AGPL-3.0.txt). The model is distributed separately under the model/framework license. The root UmeTrack CC BY-NC license does not replace or alter that model/framework license. See the [Ultralytics source repository](https://github.com/ultralytics/ultralytics) and [Ultralytics documentation](https://docs.ultralytics.com/) for framework information.

## Provenance

`pipeline2.pt` is a project-specific trained artifact supplied by the repository owner for this release. The training dataset, configuration, metrics, and full training provenance are not included in this repository. The checksum identifies the exact artifact but does not establish authorship or data rights. Repository owner/distributors are responsible for confirming rights to publish/redistribute the weights and any training data.

The repository owner confirmed authorization to publish this exact `pipeline2.pt` artifact in this repository on 2026-08-30. This confirmation does not add missing training dataset, configuration, or metrics provenance and does not replace downstream users' responsibility to comply with applicable licenses.

## Loading and runtime selection

PyTorch `.pt` files use pickle and may execute code when loaded. Only load this trusted checksum/source; do not load untrusted replacement weights.

Runtime and replay default to this model path:

```bash
--yolo-model models/pipeline2.pt
```

For replay, use:

```bash
--model models/pipeline2.pt
```

This deliberate path selection requires no code or default change.
