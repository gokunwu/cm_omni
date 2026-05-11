#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This script is for Linux GPU servers only."
  exit 1
fi

if ! command -v torchrun >/dev/null 2>&1; then
  echo "torchrun is required but not found in PATH."
  exit 1
fi

if ! python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "CUDA is not available. Refusing to start Linux GPU training script."
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CM_OMNI_ALLOW_MODEL_DOWNLOAD=0

: "${NNODES:=1}"
: "${NODE_RANK:=0}"
: "${MASTER_ADDR:=127.0.0.1}"
: "${MASTER_PORT:=29500}"
: "${MODEL_CONFIG:=configs/stage2_omni_pretrain_3b.yaml}"
: "${DEEPSPEED_CONFIG:=configs/deepspeed_zero3_bf16.json}"
: "${STEPS:=450000}"
: "${MICRO_BATCH_SIZE:=1}"
: "${TEXT_LEN:=4096}"
: "${IMAGE_LEN:=64}"
: "${AUDIO_LEN:=2048}"
: "${VIDEO_LEN:=1024}"
: "${RUN_READINESS_CHECK:=1}"

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  NPROC_PER_NODE="$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')"
fi

# Allow a positional config path for convenience:
#   bash scripts/11_train_omni_linux_gpu.sh configs/stage2_omni_pretrain_3b.yaml
if [[ $# -gt 0 && "${1}" != -* ]]; then
  MODEL_CONFIG="$1"
  shift
fi

EXTRA_ARGS=("$@")

if [[ "${RUN_READINESS_CHECK}" == "1" ]]; then
  python3 -m cm_omni.training.readiness_check \
    --config "${MODEL_CONFIG}" \
    --default-stage omni_pretrain
fi

torchrun \
  --nnodes "${NNODES}" \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  -m cm_omni.training.train_omni_pretrain \
  --config "${MODEL_CONFIG}" \
  --steps "${STEPS}" \
  --batch-size "${MICRO_BATCH_SIZE}" \
  --text-len "${TEXT_LEN}" \
  --image-len "${IMAGE_LEN}" \
  --audio-len "${AUDIO_LEN}" \
  --video-len "${VIDEO_LEN}" \
  --use-deepspeed \
  --deepspeed-config "${DEEPSPEED_CONFIG}" \
  "${EXTRA_ARGS[@]}"
