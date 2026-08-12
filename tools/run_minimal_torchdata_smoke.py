#!/usr/bin/env python
"""Run a tiny UmeTrack torch_data smoke test.

This script intentionally targets one small torch_data folder so we can verify
the official data format and model path without downloading the full dataset.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from lib.batched_dataset.data_transform import preprocess
from lib.data_utils import bundles
from lib.data_utils.async_dataset import SingleFolderAsyncDataset
from lib.models.model_loader import load_pretrained_model
from run_inference_torch_data import _eval_batch, _unpack_batched_data


DEFAULT_FOLDER = (
    "UmeTrack_data/torch_data/real/hand_hand/00028/training"
)


async def _load_sample(folder: str):
    dataset = SingleFolderAsyncDataset(folder, ["mono", "labels"])
    sample = await dataset[0]
    return dataset, sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=DEFAULT_FOLDER)
    parser.add_argument("--model", default="pretrained_models/pretrained_weights.torch")
    args = parser.parse_args()

    folder = Path(args.folder)
    for name in ["mono.torch.idx", "mono.torch.bin", "labels.torch.idx", "labels.torch.bin"]:
        path = folder / name
        if not path.exists():
            raise FileNotFoundError(path)

    dataset, sample = asyncio.run(_load_sample(str(folder)))
    print(f"Loaded dataset folder: {folder}")
    print(f"Frames in folder: {len(dataset)}")

    model_input, model_target = preprocess(sample, crop_size=(96, 96))
    batched_input, batched_target = bundles.collate([(model_input, model_target)])
    print(f"Preprocessed images: {tuple(batched_input.left_images.shape)}")
    print(f"Hand index shape: {tuple(batched_input.hand_idx.shape)}")

    model = load_pretrained_model(args.model)
    model.eval()

    with torch.inference_mode():
        inference_inputs = _unpack_batched_data(batched_input, "multiv")
        frame_data, frame_desc, skel_input = inference_inputs[0]
        output = model.regress_pose_use_skeleton(frame_data, frame_desc, skel_input)
        smoke_error = _eval_batch(
            model,
            batched_input,
            batched_target,
            cur_mode="multiv",
            use_skel=True,
            device="cpu",
        )

    print(f"Output joint_angles: {tuple(output.joint_angles.shape)}")
    print(f"Output wrist_xfs: {tuple(output.wrist_xfs.shape)}")
    print(f"Smoke MPJPE mean: {float(smoke_error.mean()):.4f} mm")


if __name__ == "__main__":
    main()
