#!/usr/bin/env bash
set -euo pipefail

# Single-GPU reduced-scale launcher for quick validation runs.
: "${MODEL_CONFIG:=configs/model_tiny_debug.yaml}"
: "${NPROC_PER_NODE:=1}"
: "${STEPS:=50}"
: "${MICRO_BATCH_SIZE:=8}"
: "${SEQ_LEN:=256}"
export CM_OMNI_MINIMAL_DATA_FALLBACK="${CM_OMNI_MINIMAL_DATA_FALLBACK:-1}"

bash scripts/10_train_text_linux_gpu.sh "${MODEL_CONFIG}" "$@"
