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

"""Build an annotated dataset view for classify_objects from LeRobot recordings."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def prepare(source: Path, destination: Path) -> None:
    """Validate dataset identity and RGB channels before publishing the complete view."""
    annotations = json.loads((HERE / "classify_annotations.json").read_text())
    merged = "robodojo_classify_objects_dagger_ep100"
    if not (source / merged).is_dir():
        records = annotations.pop(merged)
        # The first two collection batches were also released internally as separate datasets.
        for batch, start, end in [("0920", 0, 44), ("1016", 44, 97)]:
            annotations[f"robodojo_classify_objects_dagger_{batch}"] = [
                {**ep, "episode_index": i} for i, ep in enumerate(records[start:end])
            ]
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        result = Path(tmp) / "data"
        result.mkdir()
        for name, records in annotations.items():
            src = (source / name).resolve(strict=True)
            out = result / name
            (out / "meta").mkdir(parents=True)
            for subdir in ["data", "videos"]:
                (out / subdir).symlink_to(
                    (src / subdir).resolve(strict=True), target_is_directory=True
                )
            for filename in [
                "info.json",
                "tasks.jsonl",
                "episodes_stats.jsonl",
                "stats.json",
            ]:
                if (src / "meta" / filename).is_file():
                    (out / "meta" / filename).symlink_to(src / "meta" / filename)
            episodes = [
                json.loads(x)
                for x in (src / "meta/episodes.jsonl").read_text().splitlines()
            ]
            with (out / "meta/episodes.jsonl").open("w") as stream:
                for ep, label in zip(episodes, records, strict=True):
                    for key in ["episode_index", "length", "source_episode"]:
                        if key in label and ep.get(key) != label[key]:
                            raise ValueError(
                                f"{name}: mismatched {key} for episode {label['episode_index']}"
                            )
                    if "rgb_mean" in label:
                        (video,) = (src / "videos").glob(
                            f"*/observation.images.cam_high/episode_{ep['episode_index']:06d}.mp4"
                        )
                        pixels = subprocess.check_output(
                            [
                                "ffmpeg",
                                "-v",
                                "error",
                                "-i",
                                str(video),
                                "-frames:v",
                                "1",
                                "-vf",
                                "scale=32:24",
                                "-f",
                                "rawvideo",
                                "-pix_fmt",
                                "rgb24",
                                "pipe:1",
                            ]
                        )
                        mean = (
                            np.frombuffer(pixels, dtype=np.uint8)
                            .reshape(-1, 3)
                            .mean(axis=0)
                        )
                        if not np.allclose(mean, label["rgb_mean"], atol=4, rtol=0):
                            raise ValueError(
                                f"{video}: frame differs from the dataset reference ({mean})"
                            )
                    ep.update(
                        {
                            k: label[k]
                            for k in (
                                "subtask_names",
                                "subtask_start_frames",
                                "takeover_frames",
                            )
                        }
                    )
                    stream.write(json.dumps(ep, ensure_ascii=False) + "\n")
            print(f"{name}: {len(records)} episodes")
        os.rename(result, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
