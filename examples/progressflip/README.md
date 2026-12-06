# Classify Objects in RoboDojo

Follow the [project README](../../README.md) to install the environment, prepare the data, train the progress model and policy, and run the simulator.

## Inputs and outputs

Keep `data/`, `videos/`, and `meta/` in each LeRobot dataset. Preserve the original episode order and the intervention dataset's source episode identifiers. Preparation checks episode identities and reference frames, then links the recordings into the annotated view. Keep the source datasets in place while using that view.

| Stage | Output under `PF_RUN` |
| --- | --- |
| `prepare` | `data/` with stage boundaries and takeover frames |
| `prm` | `prm/classify_prm/checkpoints/` with progress model checkpoints |
| `label` | `labels/<dataset>/scores.parquet` and `weights.parquet`, keyed by episode and frame |
| `policy` | `policy/classify_policy/checkpoints/` with policy checkpoints |

## Configuration

- [Progress model training](../offline_rl/config/progressflip_classify_prm.yaml)
- [QDW-BC policy training](../offline_rl/config/progressflip_classify_policy.yaml)
- [RoboDojo evaluation](../../evaluations/robodojo/robodojo_classify_progressflip.yaml)

The launcher uses the final checkpoints from the default training runs. To use a different checkpoint, set `PF_PRM` before labeling or `PF_POLICY` before evaluation to the corresponding `actor` directory.
