#!/usr/bin/env bash
# Reference only. The online latent rollout integration is not bundled.
set -euo pipefail
if [[ "${LSC_ALLOW_TEMPLATE:-0}" != 1 ]]; then
  echo "Template disabled. Read docs/implementation.md before adapting this launcher." >&2
  exit 2
fi
# Project root = parent of this script's directory (code/..). Override with LSC_ROOT if needed.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${LSC_ROOT:-$(dirname "$CODE")}"
CKPT=${1:-$ROOT/checkpoints/sft_coconut}   # Stage-1 output
TRAIN_PARQUET=$ROOT/data/processed/rl_train.parquet
VAL_PARQUET=$ROOT/data/processed/rl_val.parquet
NGPU=${NGPU:-8}

cd "$CODE"
export PYTHONPATH=$CODE:${PYTHONPATH:-}

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$TRAIN_PARQUET" \
  data.val_files="$VAL_PARQUET" \
  data.image_key=images \
  data.max_prompt_length=4096 \
  data.max_response_length=512 \
  data.train_batch_size=32 \
  actor_rollout_ref.model.path="$CKPT" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=5 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  custom_reward_function.path="$CODE/verl_reward.py" \
  custom_reward_function.name=compute_score \
  trainer.n_gpus_per_node=$NGPU \
  trainer.nnodes=1 \
  trainer.total_epochs=2 \
  trainer.project_name=latentspacecog \
  trainer.experiment_name=raven_latent_grpo \
  trainer.default_local_dir="$ROOT/checkpoints/rl_latent" \
  trainer.logger=[console] \
  "$@"
