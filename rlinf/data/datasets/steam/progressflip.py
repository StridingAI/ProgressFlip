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

"""Intervention-aware frame pairs and per-stage quality weighting for ProgressFlip."""

import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .binning import _signed_stride_to_bin
from .pair_dataset import BinaryPairInferenceDataset, PairDataset


def episode_metadata(dataset: Path) -> list[dict]:
    """Load the stage and takeover boundaries from an annotated LeRobot v2 dataset."""
    with (Path(dataset) / "meta/episodes.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def stages(episode: dict):
    """Yield each observed stage as a half-open interval."""
    starts = episode["subtask_start_frames"]
    length = episode["length"]
    names = episode["subtask_names"]
    if len(starts) != len(names) or not starts or starts[0] != 0:
        raise ValueError(
            f"Missing stage boundaries for episode {episode['episode_index']}"
        )
    for name, start, end in zip(names, starts, [*starts[1:], length], strict=True):
        if not 0 <= start < end <= length:
            raise ValueError(f"Invalid stage interval [{start}, {end})")
        yield name, start, end


class TakeoverPairs(PairDataset):
    """Forward failure pairs before the first takeover and reversible pairs after the last."""

    def __init__(self, dataset_path: str, *, camera_keys, k: int, num_bins: int):
        super().__init__(
            dataset_path=dataset_path,
            camera_keys=camera_keys,
            k=k,
            num_bins=num_bins,
            dataset_type="sft",
            only_success=True,
        )
        self.anchors = []
        for episode in episode_metadata(Path(dataset_path)):
            idx = episode["episode_index"]
            for _, lo, hi in stages(episode):
                switches = [t for t in episode["takeover_frames"] if lo <= t < hi]
                if switches:
                    first, last = min(switches), max(switches)
                    self.anchors.extend(
                        (idx, t, first, True, False) for t in range(lo, first - 1)
                    )
                    for t in range(last, hi - 1):
                        self.anchors.extend(
                            [(idx, t, hi, False, False), (idx, t, hi, False, True)]
                        )
        if not self.anchors:
            raise ValueError(f"No takeover pairs in {dataset_path}")

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, index: int) -> dict:
        ep, t, end, failure, reverse = self.anchors[index]
        stride = int(self._rng_for_worker().integers(1, min(self.k, end - 1 - t) + 1))
        left, right = (t + stride, t) if reverse else (t, t + stride)
        images, future = self.source.get_raw_pair(
            ep, left, right, camera_keys=self.camera_keys
        )
        sample = self._build_sample(
            episode=ep,
            frame_idx_t=left,
            frame_idx_tk=right,
            prompt=self._resolve_prompt_from_sample(images, ep, left),
            label=_signed_stride_to_bin(right - left, self.k, self.num_bins),
            raw_t=images,
            raw_tk=future,
        )
        sample["failure"] = failure
        return sample


class ClampedPairs(BinaryPairInferenceDataset):
    """Stop the scoring horizon at the next takeover, including the takeover frame."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.switches = {
            ep["episode_index"]: sorted(ep.get("takeover_frames", []))
            for ep in episode_metadata(Path(kwargs["dataset_path"]))
        }

    def _resolve_pair_position(self, pair_position: int) -> tuple[int, int, int]:
        ep, t, future = super()._resolve_pair_position(pair_position)
        switches = self.switches[ep]
        i = bisect_left(switches, t)
        if i < len(switches):
            future = min(switches[i], future)
        return ep, t, future


def difficulty_factors(
    metadata: dict[str, list[dict]], dagger_names: set[str]
) -> dict[str, float]:
    """Estimate smoothed intervention risk per reached stage instance and scale by frame mix."""
    reached, failed, frames = Counter(), Counter(), Counter()
    for dataset, episodes in metadata.items():
        for ep in episodes:
            for stage, start, end in stages(ep):
                frames[stage] += end - start
                if dataset in dagger_names:
                    reached[stage] += 1
                    failed[stage] += any(
                        start <= t < end for t in ep["takeover_frames"]
                    )
    if not reached:
        raise ValueError("No annotated intervention stages")
    risk = {s: (failed[s] + 1) / (count + 2) for s, count in reached.items()}
    average = sum(frames[s] * p for s, p in risk.items()) / sum(frames[s] for s in risk)
    return {s: 1 + p / average for s, p in risk.items()}


def frame_weights(
    scores: pd.DataFrame,
    episodes: list[dict],
    factors: dict[str, float],
    beta: float = 1.0,
) -> pd.DataFrame:
    """Align scores by episode/frame key and normalize weights within one source."""
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    parts = []
    for ep in episodes:
        count = ep["length"]
        factor = np.empty(count, dtype=np.float64)
        for name, start, end in stages(ep):
            factor[start:end] = factors.get(name, 2.0)
        parts.append(
            pd.DataFrame(
                {
                    "episode_index": ep["episode_index"],
                    "frame_index": np.arange(count),
                    "factor": factor,
                }
            )
        )
    keys = ["episode_index", "frame_index"]
    rows = pd.concat(parts, ignore_index=True).merge(
        scores, on=keys, how="outer", validate="one_to_one"
    )
    if rows[["factor", "advantage_continuous"]].isna().any().any():
        raise ValueError("Scores do not cover exactly the annotated frames")
    delta = rows["advantage_continuous"].to_numpy()
    if not np.isfinite(delta).all() or (np.abs(delta) > 1.0001).any():
        raise ValueError("Expected finite normalized progress in [-1,1]")
    weights = rows["factor"] * np.exp(np.minimum(delta / beta, np.log(20.0)))
    rows["weight"] = (weights / weights.mean()).astype("float32")
    return rows[[*keys, "weight"]]


def load_frame_weights(directory: str, dataset: str) -> dict:
    """Read the continuous weights keyed by local episode and frame."""
    rows = pd.read_parquet(Path(directory) / Path(dataset).name / "weights.parquet")
    values = rows.set_index(["episode_index", "frame_index"], verify_integrity=True)[
        "weight"
    ]
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected finite positive QDW-BC weights")
    return values.to_dict()
