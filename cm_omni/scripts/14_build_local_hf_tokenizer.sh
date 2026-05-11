#!/usr/bin/env bash
set -euo pipefail

: "${OUTPUT_DIR:=checkpoints/tokenizers/qwen25_omni_hf}"
: "${VOCAB_SIZE:=151936}"
: "${MIN_FREQUENCY:=2}"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/14_build_local_hf_tokenizer.sh <jsonl_path> [jsonl_path ...]"
  echo "Example: bash scripts/14_build_local_hf_tokenizer.sh cm_omni_minimal_datasets/data/text_pretrain_train.jsonl"
  exit 2
fi

python3 scripts/14_build_local_hf_tokenizer.py \
  --input-jsonl "$@" \
  --output-dir "${OUTPUT_DIR}" \
  --vocab-size "${VOCAB_SIZE}" \
  --min-frequency "${MIN_FREQUENCY}"
