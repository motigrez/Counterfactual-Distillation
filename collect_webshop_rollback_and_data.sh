MODEL=/home/hal-yuyangq/ruige/new/verl-agent/checkpoints/verl_agent_webshop/grpo_qwen2.5_7b_resume_150/global_step_200/huggingface
BASE_URL=http://localhost:8000/v1
API_KEY=EMPTY
WORKERS=100
OUTPUT_DIR=/home/hal-yuyangq/ruige/new/verl-agent/our/webshop/training_data/rollback/qwen2.5_7b_grpo_resume_step_200

python our/webshop/collect_webshop_rollback_and_data.py pipeline \
    --split-file /home/hal-yuyangq/ruige/new/verl-agent/our/webshop/webshop_splits.json \
    --train-pool-size 5000 \
    --runtime-sample-seed 200 \
    --test-size 300 \
    --runtime-sample-size 1500 \
    --base-url "$BASE_URL" \
    --api-key "$API_KEY" \
    --model "$MODEL" \
    --workers "$WORKERS" \
    --output-dir "$OUTPUT_DIR" \
    --output "$OUTPUT_DIR/sft_data.parquet" \
    --json-output "$OUTPUT_DIR/sft_data.json"
