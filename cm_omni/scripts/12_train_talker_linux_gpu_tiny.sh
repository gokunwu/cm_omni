#!/usr/bin/env bash
set -euo pipefail

# Single-GPU reduced-scale launcher for quick Stage-3 talker validation runs.
: "${MODEL_CONFIG:=configs/model_tiny_debug.yaml}"
: "${NPROC_PER_NODE:=1}"
: "${STEPS:=20}"
: "${MICRO_BATCH_SIZE:=4}"
: "${SEQ_LEN:=256}"
export CM_OMNI_MINIMAL_DATA_FALLBACK="${CM_OMNI_MINIMAL_DATA_FALLBACK:-1}"

bash scripts/12_train_talker_linux_gpu.sh "${MODEL_CONFIG}" "$@"
