# Bundled YOLO model

This directory contains the project-trained YOLO OBB artifacts:

- `pipeline0.pt` — source: `/Users/nishiyi/Documents/Pipeline/pipeline0.pt`
- SHA-256: `e97f3b40d33793f32eedfddd7c1dc4eb3a129dd15fa16c1860863324381ba371`
- `pipeline1.pt` — source: `/Users/nishiyi/Documents/Pipeline/pipeline1.pt`
- SHA-256: `b69771e3b9ea6fdd393529658eb3f6080971701e9f3caea5395519af9dad5b70`
- `pipeline2.pt` — 5,984,668 bytes
- SHA-256: `c727234d0be3f1399569e4f9d7e5d9642175d3d55d463c1fe06a2ed0c6d47943`
- `best_v4.pt` — 5,984,668 bytes
- SHA-256: `7579fe80a8e7a1b5ba6b9ae57f9fe1014d578a5df85cb8251b786b1ab45972a9`
- Ultralytics metadata: `task=obb`; class names `0=left_hand`, `1=right_hand`
- Embedded model/framework license: `AGPL-3.0`; see [Ultralytics licensing](https://ultralytics.com/license)

The complete local license text is [LICENSE-AGPL-3.0.txt](LICENSE-AGPL-3.0.txt). The model is distributed separately under the model/framework license. The root UmeTrack CC BY-NC license does not replace or alter that model/framework license. See the [Ultralytics source repository](https://github.com/ultralytics/ultralytics) and [Ultralytics documentation](https://docs.ultralytics.com/) for framework information.

## Provenance

`pipeline0.pt`, `pipeline1.pt`, `pipeline2.pt`, and `best_v4.pt` are project-specific trained artifacts supplied by the repository owner. The training dataset, configuration, metrics, and full training provenance are not included in this repository. The checksums identify the exact artifacts but do not establish authorship or data rights. Repository owner/distributors are responsible for confirming rights to publish/redistribute the weights and any training data.

The repository owner confirmed authorization to publish these exact artifacts in this repository on 2026-08-30. This confirmation does not add missing training dataset, configuration, or metrics provenance and does not replace downstream users' responsibility to comply with applicable licenses.

## Loading and runtime selection

PyTorch `.pt` files use pickle and may execute code when loaded. Only load this trusted checksum/source; do not load untrusted replacement weights.

Runtime and replay default to this model path:

```bash
--yolo-model models/pipeline2.pt
```

For replay, use:

```bash
--model models/pipeline2.pt

Switch the bundled profile without changing paths:

```bash
--model-choice pipeline0
```

Use `--model-choice best_v4` to select the previous v4 model.
```

This deliberate path selection requires no code or default change.
