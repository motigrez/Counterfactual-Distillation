export CC=/usr/bin/gcc
export CXX=/usr/bin/g++

vllm serve /home/hal-yuyangq/ruige/verl/checkpoints/rollback/webshop/qwen2.5_7b_grpo_resume_step200/global_step_24/huggingface \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.9 