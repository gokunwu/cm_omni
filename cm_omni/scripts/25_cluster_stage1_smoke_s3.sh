#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/25_cluster_stage1_smoke_s3.sh <s3_shard_url_or_pattern>"
  echo "Example: bash scripts/25_cluster_stage1_smoke_s3.sh 's3://cm-omni/stage1-text/{000000..000003}.tar'"
  exit 1
fi

S3_URL="$1"
shift || true

: "${MODEL_CONFIG:=configs/stage1_text_pretrain_3b.yaml}"
: "${NPROC_PER_NODE:=1}"
: "${STEPS:=2}"
: "${MICRO_BATCH_SIZE:=1}"
: "${SEQ_LEN:=512}"
: "${NNODES:=1}"
: "${NODE_RANK:=0}"
: "${MASTER_ADDR:=127.0.0.1}"
: "${MASTER_PORT:=29500}"

bash scripts/24_validate_s3_access.sh --url "${S3_URL}"

torchrun \
  --nnodes "${NNODES}" \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  -m cm_omni.training.train_text_pretrain \
  --config "${MODEL_CONFIG}" \
  --steps "${STEPS}" \
  --batch-size "${MICRO_BATCH_SIZE}" \
  --seq-len "${SEQ_LEN}" \
  --data-paths "${S3_URL}" \
  --log-every 1 \
  --save-every 0 \
  --eval-every 0 \
  "$@"
