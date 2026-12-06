# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Score RGB pairs and write QDW-BC weights to a new directory."""

import argparse
import os
import tempfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from rlinf.data.datasets.steam.pair_dataset import BinaryPairDataCollator
from rlinf.data.datasets.steam.progressflip import (
    ClampedPairs,
    difficulty_factors,
    episode_metadata,
    frame_weights,
)
from rlinf.models.embodiment.value_model.steam.modeling_critic import SteamCriticModel

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
DATASETS = [
    "robodojo_classify_objects_" + s for s in ["sft", "dagger_0920", "dagger_1016"]
]


def score(
    model, dataset: Path, episodes: list[dict], batch_size: int, workers: int
) -> pd.DataFrame:
    """Compute the signed score for every frame; terminal and takeover anchors are neutral."""
    pairs = ClampedPairs(
        dataset_path=str(dataset),
        camera_keys=CAMERAS,
        k=32,
        prompt=None,
        dataset_type="sft",
    )
    collate = BinaryPairDataCollator(
        processor=model.processor, max_length=model.config.max_token_len, train=False
    )
    loader = DataLoader(
        pairs, batch_size=batch_size, num_workers=workers, collate_fn=collate
    )
    device = next(model.parameters()).device
    parts = []
    with torch.inference_mode():
        for batch in loader:
            obs = batch["observation"]
            for key in ["images", "image_masks"]:
                obs[key] = {
                    camera: value.to(device) for camera, value in obs[key].items()
                }
            for key in ["tokenized_prompt", "tokenized_prompt_mask"]:
                obs[key] = obs[key].to(device)
            values = model.predict(obs).predicted_values.float().cpu().flatten()
            values[batch["frame_idx_t"] == batch["frame_idx_tk"]] = 0
            parts.append(
                pd.DataFrame(
                    {
                        "episode_index": batch["episode"],
                        "frame_index": batch["frame_idx_t"],
                        "advantage_continuous": values,
                    }
                )
            )
    parts.append(
        pd.DataFrame(
            [
                {
                    "episode_index": ep["episode_index"],
                    "frame_index": ep["length"] - 1,
                    "advantage_continuous": 0.0,
                }
                for ep in episodes
            ]
        )
    )
    return pd.concat(parts, ignore_index=True).sort_values(
        ["episode_index", "frame_index"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh label output directory: {args.output}")
    merged = "robodojo_classify_objects_dagger_ep100"
    names = [DATASETS[0], merged] if (args.data / merged).is_dir() else DATASETS
    meta = {name: episode_metadata(args.data / name) for name in names}
    factors = difficulty_factors(meta, set(names[1:]))
    model = SteamCriticModel.from_checkpoint(
        str(args.checkpoint), device=args.device, precision="bf16"
    )
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        result = Path(tmp) / "labels"
        for name, episodes in meta.items():
            dsout = result / name
            dsout.mkdir(parents=True)
            scores = score(
                model, args.data / name, episodes, args.batch_size, args.workers
            )
            weights = frame_weights(scores, episodes, factors)
            scores.to_parquet(dsout / "scores.parquet", index=False)
            weights.to_parquet(dsout / "weights.parquet", index=False)
            print(
                f"{name}: {len(weights)} frames, mean weight {weights.weight.mean():.4f}",
                flush=True,
            )
        os.rename(result, args.output)


if __name__ == "__main__":
    main()
