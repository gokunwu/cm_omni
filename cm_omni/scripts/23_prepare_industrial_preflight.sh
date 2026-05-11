#!/usr/bin/env bash
set -euo pipefail

: "${RUN_CORE_PREFLIGHT:=1}"
: "${BOOTSTRAP_CONTROL_PLANE:=1}"
: "${STATE_DIR:=ops/state}"

if [[ "${RUN_CORE_PREFLIGHT}" == "1" ]]; then
  bash scripts/19_prepare_3b_preflight.sh
fi

if [[ "${BOOTSTRAP_CONTROL_PLANE}" == "1" ]]; then
  bash scripts/20_bootstrap_industrial_control_plane.sh --state-dir "${STATE_DIR}"
fi

bash scripts/21_check_industrial_readiness.sh --state-dir "${STATE_DIR}"
echo "[industrial-preflight] all checks passed"
