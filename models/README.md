# Bundled YOLO model

This directory contains the project-trained YOLO OBB artifacts:

- `pipeline0.pt`
- SHA-256: `e97f3b40d33793f32eedfddd7c1dc4eb3a129dd15fa16c1860863324381ba371`
- `pipeline1.pt`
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

The default detector is `pipeline2`. Use `--model-choice` with `pipeline0`, `pipeline1`, `pipeline2` or `best_v4` in either entry point.

For an explicit checkpoint path, use `--yolo-model PATH` in realtime or `--model PATH` in replay. The repository also contains `fine2.pt` (SHA-256 `72a5c4f2070e35da216a63dce3ecb6f4fc3fbcf6033237f9c9b447513cbe1566`). It has no named selector or benchmark results in this release.

Only load trusted checkpoint files. PyTorch `.pt` files can contain executable pickle data.
