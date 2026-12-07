# ProgressFlip

**Learning Frame-Level Relative Progress for Long-Horizon Tasks from Human Interventions**

[Paper](https://arxiv.org/abs/2611.38804) · [Project website and videos](https://progressflip.github.io/)

![Figure 1. Relative progress before and after human takeovers, with progress traces and policy success rates for two long-horizon tasks.](assets/progressflip-overview.png)

A single robot rollout can contain a failed grasp, a human correction, and a successful recovery. ProgressFlip learns to score relative progress between observations using expert demonstrations and human takeover timestamps. Quality-Difficulty Weighted Behavior Cloning (QDW-BC) uses these frame scores and the frequency of interventions in each subtask to weight policy updates.

The example trains a π₀.₅ policy for **Classify Objects** in RoboDojo. A dual-arm robot sorts objects by category into three baskets. Training requires the two datasets listed below. Public downloads are pending.

## Installation

Clone this repository and run the following commands from its root. Use FFmpeg 7.x and a PyAV build linked against libavformat 61.

```bash
bash requirements/install.sh embodied --model openpi --env robodojo
source .venv/bin/activate
ffmpeg -version
python -c 'import av; print(av.library_versions["libavformat"])'
```

## Data and models

Place the two LeRobot v2.1 datasets under `PF_DATA`. The repository includes stage annotations, takeover frames, and policy normalization statistics.

| Dataset directory | Episodes | Frames |
| --- | ---: | ---: |
| `robodojo_classify_objects_sft` (expert) | 100 | 69,662 |
| `robodojo_classify_objects_dagger_ep100` (human intervention) | 100 | 101,910 |

Download [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-224) and [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m) for the progress model. For the policy, convert the [OpenPI π₀.₅ base checkpoint](https://github.com/Physical-Intelligence/openpi) to PyTorch safetensors with the [OpenPI converter](https://github.com/Physical-Intelligence/openpi/blob/main/examples/convert_jax_model_to_pytorch.py).

Point the paths below to your local files and choose a fresh output directory.

```bash
export PF_DATA="$PWD/data/lerobot"
export PF_RUN="$PWD/runs/classify-objects"
export PF_VISION="$PWD/models/siglip2-so400m-patch14-224"
export PF_LANGUAGE="$PWD/models/gemma-3-270m"
export PF_BASE="$PWD/models/pi05_base_pytorch"
run=examples/progressflip/run.sh
```

## Training

Run these commands in order in the same shell.

```bash
bash "$run" prepare   # Validate the data and attach the annotations
bash "$run" prm       # Train the progress reward model
bash "$run" label     # Score the frames and compute QDW-BC weights
bash "$run" policy    # Fine-tune the policy
```

## Evaluation

Install the [RoboDojo scene assets](docs/source-en/rst_source/examples/embodied/robodojo.rst), then evaluate the trained policy.

```bash
bash "$run" eval
```

See the [example guide](examples/progressflip/README.md) for output files and configuration links.

## Citation and Acknowledgement

If you use ProgressFlip in your research, please cite our paper.

```bibtex
@misc{gu2026progressflip,
  title = {ProgressFlip: Learning Frame-Level Relative Progress for Long-Horizon Tasks from Human Interventions},
  author = {Qiuyi Gu and Zhipeng Hu and Jinyang Xiao and Feng Gao and
            Shu'ang Yu and Zhihao Liu and Wenhao Tang and Pengcheng Xia and
            Yuanfan Xu and Xiaodan Liang and Jincheng Yu and Yu Wang and
            Chao Yu and Xinlei Chen},
  year = {2026},
  eprint = {2611.38804},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2611.38804}
}
```

ProgressFlip builds on [RLinf](https://github.com/RLinf/RLinf), [OpenPI](https://github.com/Physical-Intelligence/openpi), and [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo). The code is distributed under the [Apache License 2.0](LICENSE).
