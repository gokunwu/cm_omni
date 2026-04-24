#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This script is for Linux GPU servers only."
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CM_OMNI_ALLOW_MODEL_DOWNLOAD=0

: "${NNODES:=1}"
: "${NPROC_PER_NODE:=8}"
: "${NODE_RANK:=0}"
: "${MASTER_ADDR:=127.0.0.1}"
: "${MASTER_PORT:=29500}"

torchrun \
  --nnodes "${NNODES}" \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  -m cm_omni.training.train_omni_pretrain \
  --config configs/model_3b_qwen25_omni_style.yaml \
  --steps 450000 \
  --batch-size 1 \
  --text-len 4096 \
  --image-len 64 \
  --audio-len 2048 \
  --video-len 1024 \
  --use-fsdp \
  --use-deepspeed \
  --deepspeed-config configs/deepspeed_zero3_bf16.json
