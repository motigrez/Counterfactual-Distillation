set -x
export RAY_memory_usage_threshold=0.98

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export WANDB_API_KEY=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

num_cpus_per_env_worker=0.1

train_data_size=16
# Increase this to 150 if you want one validation pass to cover the full current test pool at once.
val_data_size=64
group_size=8

scienceworld_root=/home/hal-yuyangq/ruige/ScienceWorld
scienceworld_dataset=$scienceworld_root/dataset.json
scienceworld_data_dir=/home/hal-yuyangq/ruige/new/verl-agent/data/scienceworld

# ScienceWorld now samples tasks from fixed train/test pools defined in dataset.json.
# The parquet files here are lightweight placeholders that only control batch size.
python3 -m examples.data_preprocess.preprocess_scienceworld_dataset \
    --dataset $scienceworld_dataset \
    --local_dir $scienceworld_data_dir \
    --sampling_mode env_pool \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$scienceworld_data_dir/train.parquet \
    data.val_files=$scienceworld_data_dir/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=6000 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-7B-Instruct \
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
    env.rollout.n=$group_size \
    env.scienceworld.source_path=$scienceworld_root \
    env.scienceworld.dataset_path=$scienceworld_dataset \
    env.scienceworld.simplification_str='easy' \
    env.scienceworld.train_split=train \
    env.scienceworld.val_split=test \
    env.debug.enable=True \
    env.debug.log_every_n_rollouts=50 \
    env.debug.num_examples=2 \
    env.memory.strategy=long_tail \
    env.memory.observation_max_chars=100 \
    env.memory.recency_power=1.5 \
    env.memory.always_include_last=True \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_scienceworld' \
    trainer.experiment_name='grpo_qwen2.5_7b_scienceworld' \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=2 \
    trainer.save_freq=30 \
    trainer.test_freq=10 \
    trainer.total_epochs=200 \
    trainer.val_before_train=True \
    $@ 2>&1 | tee logs/qwen2.5_7b_grpo_scienceworld.log
