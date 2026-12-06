# ProgressFlip

**Learning Frame-Level Relative Progress for Long-Horizon Tasks from Human Interventions**

[Paper](https://arxiv.org/abs/2611.38804) · [Project website and videos](https://progressflip.github.io/) · [中文](README.zh-CN.md)

![Figure 1. Relative progress before and after human takeovers, with progress traces and policy success rates for two long-horizon tasks.](assets/progressflip-overview.png)

A single robot rollout can contain a failed grasp, a human correction, and a successful recovery. ProgressFlip is a progress reward model (PRM) that learns from expert demonstrations and human takeover timestamps to score the relative progress between two observations. Quality-Difficulty Weighted Behavior Cloning (QDW-BC) uses these frame scores and the frequency of interventions in each subtask to weight policy updates.

This repository includes the training and evaluation code for **Classify Objects** in RoboDojo. The π₀.₅ policy controls a dual-arm robot that sorts objects by category into three baskets.

**Dataset availability.** Training requires the 100 expert and 100 intervention episodes described below. Public downloads are pending.

## Set up the environment

Use a Linux machine with NVIDIA GPUs. The training commands below use eight GPUs on one node. Install the OpenPI environment and verify that FFmpeg is version 7.x and PyAV reports major version 61 for `libavformat`.

```bash
git clone https://github.com/StridingAI/ProgressFlip.git
cd ProgressFlip
bash requirements/install.sh embodied --model openpi --env robodojo
source .venv/bin/activate
ffmpeg -version
python -c 'import av; print(av.library_versions["libavformat"])'
```

## Prepare the inputs

Place these two LeRobot v2.1 datasets under `PF_DATA`. The repository includes the stage annotations, takeover frames, and policy normalization statistics.

| Directory | Episodes | Frames |
| --- | ---: | ---: |
| `robodojo_classify_objects_sft` (expert, corrected RGB) | 100 | 69,662 |
| `robodojo_classify_objects_dagger_ep100` (human intervention) | 100 | 101,910 |

Download [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-224) and [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m) for the progress model. For the policy, convert the [π₀.₅ base checkpoint](https://github.com/Physical-Intelligence/openpi) to PyTorch safetensors using the [OpenPI converter](https://github.com/Physical-Intelligence/openpi/blob/main/examples/convert_jax_model_to_pytorch.py). Set the paths below to your local copies and choose a fresh output directory.

```bash
export PF_DATA="$PWD/data/lerobot"
export PF_RUN="$PWD/runs/classify-rgb"
export PF_VISION="$PWD/models/siglip2-so400m-patch14-224"
export PF_LANGUAGE="$PWD/models/gemma-3-270m"
export PF_BASE="$PWD/models/pi05_base_pytorch"
run=examples/progressflip/run.sh
```

## Train the progress model and policy

Run the commands in order from the repository root in the same shell. Preparation validates the recordings and attaches the annotations. After 8,000 PRM updates, the labeling step writes a score and a QDW-BC weight for every frame. Policy training uses these weights for 10,000 updates.

```bash
bash "$run" prepare
bash "$run" prm actor.micro_batch_size=16
export PF_PRM="$PF_RUN/prm/classify_prm/checkpoints/global_step_8000/actor"
bash "$run" label --batch-size 32 --workers 6
bash "$run" policy actor.micro_batch_size=16
```

See the [training guide](examples/progressflip/README.md) for the sampling scheme and output files.

## Evaluate in RoboDojo

Install the [RoboDojo scene assets](docs/source-en/rst_source/examples/embodied/robodojo.rst) before starting the simulator. The [evaluation configuration](evaluations/robodojo/robodojo_classify_progressflip.yaml) selects 50 layouts (IDs 0–49) with a limit of 2,000 steps per episode.

```bash
export PF_POLICY="$PF_RUN/policy/classify_policy/checkpoints/global_step_10000/actor"
bash "$run" eval
```

## Acknowledgments

ProgressFlip builds on [RLinf](https://github.com/RLinf/RLinf), [OpenPI](https://github.com/Physical-Intelligence/openpi), and [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo). The code is distributed under the [Apache License 2.0](LICENSE).
