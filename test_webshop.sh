MODE=avg
MODEL=/home/hal-yuyangq/ruige/verl/checkpoints/rollback/webshop/qwen2.5_7b_grpo_resume_step200/global_step_24/huggingface
BASE_URL=http://localhost:8000/v1
API_KEY=EMPTY
WORKERS=100
K=4
OUTPUT_DIR=/home/hal-yuyangq/ruige/new/verl-agent/our/webshop/test_results/pass@1/qwen2.5_7b_grpo_resume_step_200_sft

python our/webshop/eval_webshop_passk.py \
    --split-file /home/hal-yuyangq/ruige/new/verl-agent/our/webshop/webshop_splits.json \
    --split test \
    --mode "$MODE" \
    --k "$K" \
    --base-url "$BASE_URL" \
    --api-key "$API_KEY" \
    --model "$MODEL" \
    --workers "$WORKERS" \
    --output-dir "$OUTPUT_DIR"
