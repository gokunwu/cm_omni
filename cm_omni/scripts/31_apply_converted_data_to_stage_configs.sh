#!/usr/bin/env bash
set -euo pipefail

CONVERTED_ROOT="${1:-data/open_omni_converted}"

python3 scripts/31_apply_converted_data_to_stage_configs.py \
  --converted-root "${CONVERTED_ROOT}" \
  --stage1-config configs/stage1_text_pretrain_3b.yaml \
  --stage2-config configs/stage2_omni_pretrain_3b.yaml \
  --stage3-config configs/stage3_talker_3b.yaml

echo "[ok] configs updated from converted root: ${CONVERTED_ROOT}"
