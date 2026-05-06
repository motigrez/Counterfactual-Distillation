python our/sokoban/collect_sokoban_rollback_and_data.py pipeline \
    --subset-size 1000 \
    --num-groups 8 \
    --subset-seed 300 \
    --model /home/hal-yuyangq/ruige/new/verl-agent/checkpoints/verl_agent_sokoban/grpo_qwen2.5_7b_text_resume_210_step250/global_step_300/huggingface \
    --workers 100 \
    --output-dir our/sokoban/training_data/rollback/grpo_resume_210_step300 \
    --output our/sokoban/training_data/rollback/grpo_resume_210_step300/sft_data.parquet 