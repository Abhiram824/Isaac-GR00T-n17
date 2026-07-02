#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${REPO}/.." && pwd)}"

GEAR_REPO="${GEAR_REPO:-${WORKSPACE_ROOT}/GR00T-WholeBodyControl}"
ROBOCASA_REPO="${ROBOCASA_REPO:-${WORKSPACE_ROOT}/robocasa-dev-sonic-vla}"
ROBOSUITE_REPO="${ROBOSUITE_REPO:-${WORKSPACE_ROOT}/robosuite}"

if [ -x "${REPO}/.venv/bin/python" ]; then
  GROOT_PY=("${REPO}/.venv/bin/python")
else
  GROOT_PY=(uv run python)
fi

cd "${REPO}"
echo "[check] Isaac-GR00T repo: ${REPO}"
"${GROOT_PY[@]}" - <<'PY'
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

tag = EmbodimentTag.resolve("UNITREE_G1_SONIC")
print("[check] embodiment:", tag)
print("[check] action keys:", MODALITY_CONFIGS["unitree_g1_sonic"]["action"].modality_keys)
PY

echo "[check] workspace root: ${WORKSPACE_ROOT}"

if [ -d "${GEAR_REPO}" ]; then
  echo "[check] gear repo: ${GEAR_REPO}"
  INFERENCE_PY="${INFERENCE_PY:-${GEAR_REPO}/.venv_inference/bin/python}"
  if [ -x "${INFERENCE_PY}" ]; then
    PYTHONPATH="${GEAR_REPO}:${PYTHONPATH:-}" "${INFERENCE_PY}" - <<'PY'
import gear_sonic.scripts.run_vla_inference
print("[check] run_vla_inference import: ok")
PY
  else
    echo "[check] skip gear inference import; missing ${INFERENCE_PY}"
  fi
else
  echo "[check] skip gear repo; missing ${GEAR_REPO}"
fi

if [ -d "${ROBOCASA_REPO}" ] && [ -d "${GEAR_REPO}" ]; then
  SIM_PY="${SIM_PY:-${GEAR_REPO}/.venv_sim/bin/python}"
  if [ -x "${SIM_PY}" ]; then
    PYTHONPATH="${GEAR_REPO}:${REPO}:${ROBOCASA_REPO}:${ROBOSUITE_REPO}:${PYTHONPATH:-}" "${SIM_PY}" - <<'PY'
from examples.GR00TWholeBodyControl.robocasa_sonic import episode, protocol, run_vla_eval
import robocasa.scripts.collect_sonic_demos

print("[check] Isaac N1.7 eval modules: ok")
print("[check] collect_sonic_demos import: ok")
PY
  else
    echo "[check] skip RoboCasa import; missing ${SIM_PY}"
  fi
else
  echo "[check] skip RoboCasa import; missing ${ROBOCASA_REPO} or ${GEAR_REPO}"
fi

if [ -d "${ROBOSUITE_REPO}" ]; then
  echo "[check] robosuite repo: ${ROBOSUITE_REPO}"
else
  echo "[check] skip robosuite repo; missing ${ROBOSUITE_REPO}"
fi

echo "[check] done"
