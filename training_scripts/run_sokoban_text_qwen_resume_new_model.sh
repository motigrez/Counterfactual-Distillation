set -x
export RAY_memory_usage_threshold=0.98

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export WANDB_API_KEY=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

num_cpus_per_env_worker=0.1

# New actor/ref initialization source: the further fine-tuned HF model.
model_path=/home/hal-yuyangq/ruige/verl/checkpoints/rollback/sokoban/qwen2.5_7b_grpo_resume_180_step250/global_step_10/huggingface

# Resume sampler/global_step from the original GRPO checkpoint.
resume_from_path=/home/hal-yuyangq/ruige/new/verl-agent/checkpoints/verl_agent_sokoban/grpo_qwen2.5_7b_text_resume_180_210/global_step_250

train_data_size=32
val_data_size=128
group_size=8

python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --local_dir /home/hal-yuyangq/ruige/new/verl-agent/data \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=/home/hal-yuyangq/ruige/new/verl-agent/data/text/train.parquet \
    data.val_files=/home/hal-yuyangq/ruige/new/verl-agent/data/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=1024 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$model_path \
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
    env.env_name=Sokoban \
    env.seed=0 \
    env.max_steps=15 \
    env.history_length=2 \
    env.rollout.n=$group_size \
    env.sokoban.mode='tiny_rgb_array' \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_sokoban' \
    trainer.experiment_name='grpo_qwen2.5_7b_text_resume_180_step250' \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs=350 \
    trainer.val_before_train=True \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path=$resume_from_path \
    trainer.resume_load_actor_checkpoint=False \
    trainer.resume_load_critic_checkpoint=False \
    trainer.resume_load_dataloader_state=True \
    2>&1 | tee logs/qwen2.5_7b_grpo_sokoban_text_resume_180_step250.log
