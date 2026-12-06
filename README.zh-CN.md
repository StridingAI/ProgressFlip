# ProgressFlip

**Learning Frame-Level Relative Progress for Long-Horizon Tasks from Human Interventions**

[论文](https://arxiv.org/abs/2611.38804) · [项目网站与视频](https://progressflip.github.io/) · [English](README.md)

![图 1：人类接管前后的相对进度，以及调酒和清理桌面两项长程任务的进度曲线与策略成功率。](assets/progressflip-overview.png)

同一条轨迹中，机器人可能先抓取失败，随后由人接管，再继续推进任务。ProgressFlip 是一个进度奖励模型（PRM），利用专家演示和接管时刻学习判断两帧观测之间的相对进度。质量与难度加权的行为克隆（QDW-BC）根据逐帧进度和各子任务的接管频率，为策略训练样本分配权重。

公开示例采用 RoboDojo 的 **Classify Objects** 任务，用 π₀.₅ 控制双臂机器人，将物体按类别分拣到三个篮子中。

**数据获取**　训练需要下文列出的 100 条专家轨迹和 100 条人类接管轨迹，公开下载链接待发布。

## 安装环境

训练命令按单机八卡配置编写。在配有 NVIDIA GPU 的 Linux 机器上安装 OpenPI 环境，检查 FFmpeg 版本为 7.x，并确认 PyAV 输出的 `libavformat` 主版本为 61。

```bash
git clone https://github.com/StridingAI/ProgressFlip.git
cd ProgressFlip
bash requirements/install.sh embodied --model openpi --env robodojo
source .venv/bin/activate
ffmpeg -version
python -c 'import av; print(av.library_versions["libavformat"])'
```

## 准备数据和模型

将下列两份 LeRobot v2.1 数据放入 `PF_DATA`。仓库已包含子任务标注、接管帧和策略归一化统计量。

| 目录 | 轨迹数 | 帧数 |
| --- | ---: | ---: |
| `robodojo_classify_objects_sft`（专家演示，已校正 RGB） | 100 | 69,662 |
| `robodojo_classify_objects_dagger_ep100`（人类接管） | 100 | 101,910 |

进度模型需要 [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-224) 和 [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m)。策略模型需要用 [OpenPI 转换工具](https://github.com/Physical-Intelligence/openpi/blob/main/examples/convert_jax_model_to_pytorch.py) 将 [π₀.₅ 基础权重](https://github.com/Physical-Intelligence/openpi) 转成 PyTorch safetensors。将下列路径指向本地文件，并为本次训练指定新的输出目录。

```bash
export PF_DATA="$PWD/data/lerobot"
export PF_RUN="$PWD/runs/classify-rgb"
export PF_VISION="$PWD/models/siglip2-so400m-patch14-224"
export PF_LANGUAGE="$PWD/models/gemma-3-270m"
export PF_BASE="$PWD/models/pi05_base_pytorch"
run=examples/progressflip/run.sh
```

## 训练进度模型和策略

在仓库根目录的同一个终端中依次运行以下命令。数据准备完成后，先训练 8,000 步进度模型，再为每帧计算相对进度和 QDW-BC 权重，最后用这些权重训练 10,000 步策略。

```bash
bash "$run" prepare
bash "$run" prm actor.micro_batch_size=16
export PF_PRM="$PF_RUN/prm/classify_prm/checkpoints/global_step_8000/actor"
bash "$run" label --batch-size 32 --workers 6
bash "$run" policy actor.micro_batch_size=16
```

采样方式和各阶段输出见[训练指南](examples/progressflip/README.md)。

## 仿真评测

先按照 [RoboDojo 安装说明](docs/source-en/rst_source/examples/embodied/robodojo.rst) 下载场景资源。[默认评测配置](evaluations/robodojo/robodojo_classify_progressflip.yaml) 使用编号 0–49 的 50 个布局，每条轨迹最多执行 2,000 步。

```bash
export PF_POLICY="$PF_RUN/policy/classify_policy/checkpoints/global_step_10000/actor"
bash "$run" eval
```

## 致谢

本项目基于 [RLinf](https://github.com/RLinf/RLinf)、[OpenPI](https://github.com/Physical-Intelligence/openpi) 和 [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 开发。代码采用 [Apache License 2.0](LICENSE)。
