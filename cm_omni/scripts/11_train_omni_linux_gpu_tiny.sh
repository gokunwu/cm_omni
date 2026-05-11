#!/usr/bin/env bash
set -euo pipefail

# Single-GPU reduced-scale launcher for quick Stage-2 omni validation runs.
: "${MODEL_CONFIG:=configs/model_tiny_debug.yaml}"
: "${NPROC_PER_NODE:=1}"
: "${STEPS:=20}"
: "${MICRO_BATCH_SIZE:=2}"
: "${TEXT_LEN:=64}"
: "${IMAGE_LEN:=8}"
: "${AUDIO_LEN:=32}"
: "${VIDEO_LEN:=12}"
export CM_OMNI_MINIMAL_DATA_FALLBACK="${CM_OMNI_MINIMAL_DATA_FALLBACK:-1}"

bash scripts/11_train_omni_linux_gpu.sh "${MODEL_CONFIG}" "$@"
