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

"""Expose base parameters and task normalization together without changing the base model."""

import argparse
import os
import tempfile
from pathlib import Path


def prepare(base: Path, dest: Path) -> None:
    base = base.resolve(strict=True)
    stats = Path(__file__).resolve().with_name("norm_stats.json")
    asset = Path("robodojo_classify_objects_sft/norm_stats.json")
    from safetensors import safe_open

    shards = list(base.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"Expected converted OpenPI safetensors in {base}")
    parameter_keys = set()
    for shard in shards:
        with safe_open(shard, framework="pt") as reader:
            parameter_keys.update(reader.keys())
    if (
        not any(k.startswith("paligemma_with_expert.") for k in parameter_keys)
        or "time_mlp_in.weight" not in parameter_keys
    ):
        raise ValueError("Expected π0.5 parameters in official OpenPI PyTorch layout")
    if dest.exists():
        if (dest / asset).resolve() == stats and all(
            (dest / p.name).resolve() == p.resolve() for p in base.glob("*.safetensors")
        ):
            return
        raise FileExistsError(f"Existing model view has different assets: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        view = Path(tmp) / "model"
        (view / asset.parent).mkdir(parents=True)
        (view / asset).symlink_to(stats)
        for p in base.iterdir():
            if p.is_file():
                (view / p.name).symlink_to(p)
        os.rename(view, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.base, args.dest)
