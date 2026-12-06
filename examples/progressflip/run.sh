#!/usr/bin/env bash
set -euo pipefail
export REPO_PATH="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$REPO_PATH${PYTHONPATH:+:$PYTHONPATH}"
export USE_TF=0 TOKENIZERS_PARALLELISM=false
: "${PF_RUN:?Set PF_RUN to an absolute output directory}"
[[ "$PF_RUN" == /* ]] || { echo "PF_RUN must be absolute" >&2; exit 2; }
example="$REPO_PATH/examples/progressflip"
offline="$REPO_PATH/examples/offline_rl"
stage="${1:?Expected prepare, prm, label, policy, or eval}"
shift
datasets=()
if [[ -d "$PF_RUN/data/robodojo_classify_objects_dagger_ep100" ]]; then
  case "$stage" in
    prm) dagger_weight=0.08 ;;
    policy) dagger_weight=1 ;;
  esac
  if [[ "$stage" == prm || "$stage" == policy ]]; then
    expert="$PF_RUN/data/robodojo_classify_objects_sft"
    dagger="$PF_RUN/data/robodojo_classify_objects_dagger_ep100"
    datasets=("data.train_data_paths=[{dataset_path:'$expert',type:sft,weight:1},{dataset_path:'$dagger',type:dagger,weight:$dagger_weight}]")
  fi
fi
case "$stage" in
  prepare)
    python "$example/prepare.py" "${PF_DATA:?Set PF_DATA}" "$PF_RUN/data"
    ;;
  prm)
    python "$offline/advantage_labeling/steam/train_steam.py" --config-path "$offline/config" \
      --config-name progressflip_classify_prm "runner.logger.log_path=$PF_RUN/prm" "${datasets[@]}" "$@"
    ;;
  label)
    python "$example/label.py" "$PF_RUN/data" "${PF_PRM:-$PF_RUN/prm/classify_prm/checkpoints/global_step_8000/actor}" "$PF_RUN/labels" "$@"
    ;;
  policy)
    python "$example/policy_assets.py" "${PF_BASE:?Set PF_BASE to the converted pi0.5 base}" "$PF_RUN/pi05"
    python "$offline/policy_optimization/cfg_rl/train_cfg.py" --config-path "$offline/config" \
      --config-name progressflip_classify_policy "runner.logger.log_path=$PF_RUN/policy" "${datasets[@]}" "$@"
    ;;
  eval)
    export PF_POLICY="${PF_POLICY:-$PF_RUN/policy/classify_policy/checkpoints/global_step_10000/actor}"
    bash "$REPO_PATH/evaluations/run_eval.sh" robodojo robodojo_classify_progressflip "$@"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
