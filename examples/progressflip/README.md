# ProgressFlip on RoboDojo

Train a relative progress reward model (PRM) from expert demonstrations and human interventions, then use its frame scores and stage difficulty to fine-tune a π₀.₅ manipulation policy with QDW-BC. The example task is **classify_objects**: “Sort the objects by category into the three baskets.”

[Paper](https://arxiv.org/abs/2611.38804) · [Project and videos](https://progressflip.github.io)

## Inputs

Use Linux, NVIDIA GPUs, FFmpeg 7.x, and the RLinf OpenPI environment. Run the commands below from the repository root. For simulator setup and scene assets, follow the [RoboDojo installation instructions](../../docs/source-en/rst_source/examples/embodied/robodojo.rst).

```bash
bash requirements/install.sh embodied --model openpi --env robodojo
source .venv/bin/activate
ffmpeg -version
```

Place the two LeRobot v2.1 datasets below under one directory. Public downloads are pending. This repository includes the episode annotations and task normalization statistics.

| Dataset directory | Episodes | Frames |
|---|---:|---:|
| `robodojo_classify_objects_sft` (corrected RGB) | 100 | 69,662 |
| `robodojo_classify_objects_dagger_ep100` | 100 | 101,910 |

Each directory contains `data/`, `videos/` and `meta/`. Keep the original episode order and DAgger source episode identifiers. Preparation checks lengths and episode identities, checks three expert frames against corrected RGB references, and attaches the ten category-specific pick/place labels and cleaned takeover timestamps. It writes a new view with links to the input recordings. Keep those recordings in place.

## Train

Replace the paths below with absolute paths on your machine. Use a fresh absolute output directory and a π₀.₅ base checkpoint in **official OpenPI PyTorch safetensors** format. To convert the base from JAX, use [OpenPI's PyTorch converter](https://github.com/Physical-Intelligence/openpi/blob/main/examples/convert_jax_model_to_pytorch.py) with the π₀.₅ base configuration. The PRM uses [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-224) and [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m) model directories.

```bash
export PF_DATA=/path/to/lerobot
export PF_RUN=/path/to/runs/classify-rgb
export PF_VISION=/path/to/siglip2-so400m-patch14-224
export PF_LANGUAGE=/path/to/gemma-3-270m
export PF_BASE=/path/to/pi05_base_pytorch
run=examples/progressflip/run.sh
```

Prepare the datasets, train the PRM, score the frames and train the policy in order.

```bash
bash "$run" prepare
bash "$run" prm actor.micro_batch_size=16
export PF_PRM="$PF_RUN/prm/classify_prm/checkpoints/global_step_8000/actor"
bash "$run" label --batch-size 32 --workers 6
bash "$run" policy actor.micro_batch_size=16
```

The PRM samples offsets up to 64 frames. Within a stage with interventions, the segment before the first takeover supplies forward failure pairs for a one-sided loss. The segment after the last takeover supplies forward and reversed recovery pairs. Offline scoring looks 32 frames ahead, stops at the next takeover and assigns zero to takeover and terminal anchors.

The label step writes one `scores.parquet` and one `weights.parquet` per dataset under `$PF_RUN/labels/`. QDW-BC multiplies the exponentiated frame score by a stage factor based on intervention frequency and normalizes weights to mean one within each dataset. Policy training uses 14 action dimensions, 50-step chunks and 10,000 updates. Both trainers use the GPUs visible to RLinf. Adjust the microbatch to fit memory while keeping the global batch divisible by the number of GPUs times the microbatch.

## Evaluate

Set up the RoboDojo simulator and scene assets as described above. The RLinf evaluator loads the policy's full-weight checkpoint and the same task normalization used for training. The example selects layout IDs 0–49 with a 2,000-step episode limit.

```bash
export PF_POLICY="$PF_RUN/policy/classify_policy/checkpoints/global_step_10000/actor"
bash "$run" eval
```

This recipe uses corrected expert RGB throughout. The paper's historical classify policy was trained before the expert color correction.
