#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON="${GROOT_PYTHON:-${REPO}/.venv/bin/python}"

if [ ! -x "${PYTHON}" ]; then
  echo "GR00T Python is not executable: ${PYTHON}" >&2
  exit 1
fi

exec "${PYTHON}" "${SCRIPT_DIR}/eval_n17_atomic_tasks.py" "$@"
