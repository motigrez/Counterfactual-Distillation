#!/usr/bin/env bash
set -euo pipefail

TASK=${TASK:-sokoban}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
BASE_URL=${BASE_URL:-http://localhost:8000/v1}
API_KEY=${API_KEY:-EMPTY}
WORKERS=${WORKERS:-8}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/${TASK}/rollback}
PARQUET_OUTPUT=${PARQUET_OUTPUT:-${OUTPUT_DIR}/sft_data.parquet}
JSON_OUTPUT=${JSON_OUTPUT:-${OUTPUT_DIR}/sft_data.json}

case "${TASK}" in
  sokoban)
    python our/sokoban/collect_sokoban_rollback_and_data.py pipeline \
      --seeds "${SOKOBAN_SEEDS:-our/sokoban/sokoban_seeds.json}" \
      --split "${SPLIT:-train}" \
      --subset-size "${SUBSET_SIZE:-500}" \
      --num-groups "${NUM_GROUPS:-8}" \
      --base-url "${BASE_URL}" \
      --api-key "${API_KEY}" \
      --model "${MODEL}" \
      --workers "${WORKERS}" \
      --output-dir "${OUTPUT_DIR}" \
      --output "${PARQUET_OUTPUT}"
    ;;
  webshop)
    python our/webshop/collect_webshop_rollback_and_data.py pipeline \
      --split-file "${WEBSHOP_SPLIT_FILE:-our/webshop/webshop_splits.json}" \
      --runtime-sample-size "${SUBSET_SIZE:-500}" \
      --num-groups "${NUM_GROUPS:-8}" \
      --base-url "${BASE_URL}" \
      --api-key "${API_KEY}" \
      --model "${MODEL}" \
      --workers "${WORKERS}" \
      --output-dir "${OUTPUT_DIR}" \
      --output "${PARQUET_OUTPUT}" \
      --json-output "${JSON_OUTPUT}"
    ;;
  alfworld)
    python our/alfworld/collect_alfworld_rollback_and_data.py pipeline \
      --alfworld-config "${ALFWORLD_CONFIG:-agent_system/environments/env_package/alfworld/configs/config_tw.yaml}" \
      --split "${SPLIT:-train}" \
      --max-tasks "${SUBSET_SIZE:-500}" \
      --num-groups "${NUM_GROUPS:-8}" \
      --base-url "${BASE_URL}" \
      --api-key "${API_KEY}" \
      --model "${MODEL}" \
      --workers "${WORKERS}" \
      --output-dir "${OUTPUT_DIR}" \
      --output "${PARQUET_OUTPUT}" \
      --json-output "${JSON_OUTPUT}"
    ;;
  scienceworld)
    : "${SCIENCEWORLD_DATASET:?Set SCIENCEWORLD_DATASET to dataset.json}"
    python our/scienceworld/collect_scienceworld_rollback_and_data.py pipeline \
      --dataset "${SCIENCEWORLD_DATASET}" \
      --source-path "${SCIENCEWORLD_SRC:-}" \
      --split "${SPLIT:-train}" \
      --max-tasks "${SUBSET_SIZE:-500}" \
      --num-groups "${NUM_GROUPS:-8}" \
      --base-url "${BASE_URL}" \
      --api-key "${API_KEY}" \
      --model "${MODEL}" \
      --workers "${WORKERS}" \
      --output-dir "${OUTPUT_DIR}" \
      --output "${PARQUET_OUTPUT}" \
      --json-output "${JSON_OUTPUT}"
    ;;
  *)
    echo "Unsupported TASK=${TASK}" >&2
    exit 2
    ;;
esac
