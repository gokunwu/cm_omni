#!/usr/bin/env bash
set -euo pipefail

: "${BUILD_TOKENIZER:=1}"
: "${INIT_CODEC:=1}"
: "${FORCE_INIT_CODEC:=0}"
: "${TOKENIZER_OUTPUT_DIR:=checkpoints/tokenizers/qwen25_omni_hf}"
: "${CODEC_OUTPUT_DIR:=checkpoints/codecs/encodec_24khz}"
: "${TOKENIZER_INPUTS:=cm_omni_minimal_datasets/data/text_pretrain_train.jsonl}"

echo "[preflight] step 1/4: tokenizer assets"
if [[ "${BUILD_TOKENIZER}" == "1" ]]; then
  # shellcheck disable=SC2206
  TOK_INPUT_ARR=(${TOKENIZER_INPUTS})
  bash scripts/14_build_local_hf_tokenizer.sh "${TOK_INPUT_ARR[@]}"
else
  echo "[preflight] skip tokenizer build (BUILD_TOKENIZER=${BUILD_TOKENIZER})"
fi

echo "[preflight] step 2/4: codec assets"
if [[ "${INIT_CODEC}" == "1" ]]; then
  if [[ "${FORCE_INIT_CODEC}" != "1" ]] && [[ -f "${CODEC_OUTPUT_DIR}/config.json" ]]; then
    echo "[preflight] codec checkpoint exists, skip random init (set FORCE_INIT_CODEC=1 to overwrite)"
  else
    python3 scripts/15_init_local_encodec_checkpoint.py --output-dir "${CODEC_OUTPUT_DIR}"
  fi
else
  echo "[preflight] skip codec init (INIT_CODEC=${INIT_CODEC})"
fi

echo "[preflight] step 3/4: data manifests"
bash scripts/16_validate_data_manifest.sh configs/manifests/stage1_text_pretrain_3b_manifest.yaml
bash scripts/16_validate_data_manifest.sh configs/manifests/stage2_omni_pretrain_3b_manifest.yaml
bash scripts/16_validate_data_manifest.sh configs/manifests/stage3_talker_3b_manifest.yaml

echo "[preflight] step 4/4: readiness checks"
bash scripts/13_check_linux_gpu_readiness.sh configs/stage1_text_pretrain_3b.yaml text_pretrain
bash scripts/13_check_linux_gpu_readiness.sh configs/stage2_omni_pretrain_3b.yaml omni_pretrain
bash scripts/13_check_linux_gpu_readiness.sh configs/stage3_talker_3b.yaml talker

echo "[preflight] all checks passed"
