python our/sokoban/eval_sokoban_passk.py \
    --seeds /home/hal-yuyangq/ruige/new/verl-agent/our/sokoban/sokoban_seeds.json \
    --split test \
    --mode avg \
    --k 4 \
    --model /home/hal-yuyangq/ruige/verl/checkpoints/rollback/sokoban/qwen2.5_7b_grpo_resume_step300/global_step_17/huggingface \
    --workers 100 \
    --output-dir /home/hal-yuyangq/ruige/new/verl-agent/our/sokoban/test_results/pass@1/qwen2.5_7b_grpo_resume_210_step300_sft \