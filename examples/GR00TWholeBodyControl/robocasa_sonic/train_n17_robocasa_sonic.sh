#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Train GR00T N1.7 for RoboCasa SONIC.

Environment overrides:
  DATASET_PATH              LeRobot dataset path; separate several with ':'.
  BASE_MODEL_PATH           Base checkpoint. Default: nvidia/GR00T-N1.7-3B
  RUN_ROOT                  Output root.
  OUTPUT_DIR                Exact output directory.
  EXPERIMENT_NAME           Run name.
  NUM_GPUS                  GPUs for torchrun. Default: 8
  MAX_STEPS                 Default: 20000
  SAVE_STEPS                Default: 5000
  GLOBAL_BATCH_SIZE         Default: 32
  DATALOADER_NUM_WORKERS    Default: 4
  USE_WANDB                 Default: 1
  WANDB_PROJECT             Default: sonic-vla-n17

Extra arguments are forwarded to examples/finetune.sh.
EOF
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  usage
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${REPO}/.." && pwd)}"

STAMP="$(date +%Y%m%d_%H%M%S)"
DATASET_PATH="${DATASET_PATH:-${WORKSPACE_ROOT}/datasets/robocasa_kitchen_layout1_vr_try3_2026-06-26-17-27-10}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}"
RUN_ROOT="${RUN_ROOT:-${WORKSPACE_ROOT}/sonic_n17_runs}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-robocasa_sonic_n17_${STAMP}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/${EXPERIMENT_NAME}}"
WANDB_PROJECT="${WANDB_PROJECT:-sonic-vla-n17}"

export NUM_GPUS="${NUM_GPUS:-8}"
export MAX_STEPS="${MAX_STEPS:-20000}"
export SAVE_STEPS="${SAVE_STEPS:-5000}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
export USE_WANDB="${USE_WANDB:-1}"

# DATASET_PATH may list several datasets separated by ':' (multitask training).
IFS=':' read -r -a DATASET_PATHS <<< "${DATASET_PATH}"
for path in "${DATASET_PATHS[@]}"; do
  if [ ! -d "${path}" ]; then
    echo "Dataset path does not exist: ${path}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_DIR}"

cd "${REPO}"
if [ -f "${REPO}/.venv/bin/activate" ]; then
  # Keep torchrun and python resolved from the repo-local environment.
  # shellcheck disable=SC1091
  source "${REPO}/.venv/bin/activate"
fi

cat <<EOF
[train] repo:             ${REPO}
[train] dataset:          ${DATASET_PATH}
[train] base model:       ${BASE_MODEL_PATH}
[train] output:           ${OUTPUT_DIR}
[train] experiment:       ${EXPERIMENT_NAME}
[train] num gpus:         ${NUM_GPUS}
[train] max/save steps:   ${MAX_STEPS}/${SAVE_STEPS}
[train] wandb project:    ${WANDB_PROJECT}
EOF

exec bash examples/finetune.sh \
  --base-model-path "${BASE_MODEL_PATH}" \
  --dataset-path "${DATASET_PATH}" \
  --embodiment-tag UNITREE_G1_SONIC \
  --output-dir "${OUTPUT_DIR}" \
  --experiment-name "${EXPERIMENT_NAME}" \
  --wandb-project "${WANDB_PROJECT}" \
  --use-percentiles true \
  "$@"
