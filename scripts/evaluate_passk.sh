#!/usr/bin/env bash
set -euo pipefail

TASK=${TASK:-sokoban}
MODEL=${MODEL:?Set MODEL to a model name or local checkpoint served by the API}
BASE_URL=${BASE_URL:-http://localhost:8000/v1}
API_KEY=${API_KEY:-EMPTY}
MODE=${MODE:-avg}
K=${K:-4}
WORKERS=${WORKERS:-8}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/${TASK}/eval_${MODE}_k${K}}
MAX_TASKS=${MAX_TASKS:-500}

case "${TASK}" in
  sokoban)
    python our/sokoban/eval_sokoban_passk.py \
      --seeds "${SOKOBAN_SEEDS:-our/sokoban/sokoban_seeds.json}" \
      --split "${SPLIT:-test}" \
      --mode "${MODE}" \
      --k "${K}" \
      --base-url "${BASE_URL}" \
      --api-key "${API_KEY}" \
      --model "${MODEL}" \
      --workers "${WORKERS}" \
      --output-dir "${OUTPUT_DIR}"
    ;;
  webshop)
    python our/webshop/eval_webshop_passk.py \
      --split-file "${WEBSHOP_SPLIT_FILE:-our/webshop/webshop_splits.json}" \
      --split "${SPLIT:-test}" \
      --mode "${MODE}" \
      --k "${K}" \
      --base-url "${BASE_URL}" \
      --api-key "${API_KEY}" \
      --model "${MODEL}" \
      --workers "${WORKERS}" \
      --output-dir "${OUTPUT_DIR}"
    ;;
  alfworld)
    python our/alfworld/eval_alfworld_passk.py \
      --alfworld-config "${ALFWORLD_CONFIG:-agent_system/environments/env_package/alfworld/configs/config_tw.yaml}" \
      --split "${SPLIT:-eval_in_distribution}" \
      --max-tasks "${MAX_TASKS}" \
      --mode "${MODE}" \
      --k "${K}" \
      --base-url "${BASE_URL}" \
      --api-key "${API_KEY}" \
      --model "${MODEL}" \
      --workers "${WORKERS}" \
      --output-dir "${OUTPUT_DIR}"
    ;;
  scienceworld)
    : "${SCIENCEWORLD_DATASET:?Set SCIENCEWORLD_DATASET to dataset.json}"
    python our/scienceworld/eval_scienceworld_passk.py \
      --dataset "${SCIENCEWORLD_DATASET}" \
      --source-path "${SCIENCEWORLD_SRC:-}" \
      --split "${SPLIT:-test}" \
      --max-tasks "${MAX_TASKS}" \
      --mode "${MODE}" \
      --k "${K}" \
      --base-url "${BASE_URL}" \
      --api-key "${API_KEY}" \
      --model "${MODEL}" \
      --workers "${WORKERS}" \
      --output-dir "${OUTPUT_DIR}"
    ;;
  *)
    echo "Unsupported TASK=${TASK}" >&2
    exit 2
    ;;
esac
