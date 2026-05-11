#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/13_check_linux_gpu_readiness.sh <stage_config.yaml> [default_stage]"
  exit 2
fi

CONFIG_PATH="$1"
DEFAULT_STAGE="${2:-}"

if [[ -n "${DEFAULT_STAGE}" ]]; then
  python3 -m cm_omni.training.readiness_check --config "${CONFIG_PATH}" --default-stage "${DEFAULT_STAGE}"
else
  python3 -m cm_omni.training.readiness_check --config "${CONFIG_PATH}"
fi
