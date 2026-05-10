#!/usr/bin/env bash
set -euo pipefail
set -x

: "${SCIENCEWORLD_DATASET:?Set SCIENCEWORLD_DATASET to ScienceWorld dataset.json}"

export RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.98}
export CC=${CC:-/usr/bin/gcc}
export CXX=${CXX:-/usr/bin/g++}

DATA_DIR=${DATA_DIR:-data/scienceworld}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}
SCIENCEWORLD_SRC=${SCIENCEWORLD_SRC:-}
TRAIN_DATA_SIZE=${TRAIN_DATA_SIZE:-16}
VAL_DATA_SIZE=${VAL_DATA_SIZE:-64}
GROUP_SIZE=${GROUP_SIZE:-8}
NUM_GPUS=${NUM_GPUS:-4}
NNODES=${NNODES:-1}
NUM_CPUS_PER_ENV_WORKER=${NUM_CPUS_PER_ENV_WORKER:-0.1}

python3 -m examples.data_preprocess.preprocess_scienceworld_dataset \
  --dataset "${SCIENCEWORLD_DATASET}" \
  --local_dir "${DATA_DIR}" \
  --sampling_mode env_pool \
  --train_data_size "${TRAIN_DATA_SIZE}" \
  --val_data_size "${VAL_DATA_SIZE}"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="${DATA_DIR}/train.parquet" \
  data.val_files="${DATA_DIR}/test.parquet" \
  data.train_batch_size="${TRAIN_DATA_SIZE}" \
  data.val_batch_size="${VAL_DATA_SIZE}" \
  data.max_prompt_length=6000 \
  data.max_response_length=1024 \
  data.filter_overlong_prompts=False \
  data.truncation=error \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.use_invalid_action_penalty=True \
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
  algorithm.use_kl_in_reward=False \
  env.env_name=ScienceWorld \
  env.seed=0 \
  env.max_steps=50 \
  env.history_length=10 \
  env.rollout.n="${GROUP_SIZE}" \
  env.scienceworld.source_path="${SCIENCEWORLD_SRC}" \
  env.scienceworld.dataset_path="${SCIENCEWORLD_DATASET}" \
  env.scienceworld.simplification_str=easy \
  env.scienceworld.train_split=train \
  env.scienceworld.val_split=test \
  env.memory.strategy=long_tail \
  env.memory.observation_max_chars=100 \
  env.memory.recency_power=1.5 \
  env.memory.always_include_last=True \
  env.resources_per_worker.num_cpus="${NUM_CPUS_PER_ENV_WORKER}" \
  trainer.critic_warmup=0 \
  trainer.logger=['console'] \
  trainer.project_name=counterfactual_distillation_scienceworld \
  trainer.experiment_name=grpo_qwen_scienceworld \
  trainer.n_gpus_per_node="${NUM_GPUS}" \
  trainer.nnodes="${NNODES}" \
  trainer.save_freq=30 \
  trainer.test_freq=10 \
  trainer.total_epochs=200 \
  trainer.val_before_train=True \
  "$@"

