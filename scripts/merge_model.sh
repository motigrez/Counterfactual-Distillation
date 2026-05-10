#!/usr/bin/env bash
set -euo pipefail

: "${LOCAL_DIR:?Set LOCAL_DIR to a verl actor checkpoint directory}"
: "${TARGET_DIR:?Set TARGET_DIR to the output Hugging Face directory}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python "${REPO_ROOT}/scripts/model_merger.py" merge \
  --backend "${BACKEND:-fsdp}" \
  --local_dir "${LOCAL_DIR}" \
  --target_dir "${TARGET_DIR}"

