#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Serve a RoboCasa SONIC N1.7 checkpoint through Isaac-GR00T PolicyServer.

Usage:
  CHECKPOINT=/path/to/checkpoint PORT=5550 bash serve_n17_robocasa_sonic_policy.sh
  bash serve_n17_robocasa_sonic_policy.sh /path/to/checkpoint

Environment overrides:
  CHECKPOINT    Checkpoint path.
  HOST          Default: 0.0.0.0
  PORT          Default: 5550
  DEVICE        Default: cuda
  STRICT        Default: true

Extra arguments are forwarded to gr00t/eval/run_gr00t_server.py.
EOF
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  usage
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

if [ "${1:-}" != "" ]; then
  CHECKPOINT="${1}"
  shift
fi

CHECKPOINT="${CHECKPOINT:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5550}"
DEVICE="${DEVICE:-cuda}"
STRICT="${STRICT:-true}"

if [ -z "${CHECKPOINT}" ]; then
  echo "Missing checkpoint. Pass CHECKPOINT=... or the checkpoint path as the first argument." >&2
  exit 1
fi

cd "${REPO}"
if [ -f "${REPO}/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${REPO}/.venv/bin/activate"
fi

STRICT_ARGS=()
case "${STRICT}" in
  1|true|TRUE|yes|YES|on|ON)
    STRICT_ARGS=(--strict)
    ;;
  0|false|FALSE|no|NO|off|OFF)
    STRICT_ARGS=(--no-strict)
    ;;
  *)
    echo "Invalid STRICT value: ${STRICT}" >&2
    exit 1
    ;;
esac

exec python gr00t/eval/run_gr00t_server.py \
  --model-path "${CHECKPOINT}" \
  --embodiment-tag UNITREE_G1_SONIC \
  --device "${DEVICE}" \
  --host "${HOST}" \
  --port "${PORT}" \
  "${STRICT_ARGS[@]}" \
  "$@"
