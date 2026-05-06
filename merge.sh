
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

python "${SCRIPT_DIR}/scripts/model_merger.py" merge \
    --backend fsdp \
    --local_dir  /home/hal-yuyangq/ruige/new/verl-agent/checkpoints/verl_agent_webshop/grpo_qwen2.5_7b_resume_150/global_step_200/actor \
    --target_dir /home/hal-yuyangq/ruige/new/verl-agent/checkpoints/verl_agent_webshop/grpo_qwen2.5_7b_resume_150/global_step_200/huggingface
