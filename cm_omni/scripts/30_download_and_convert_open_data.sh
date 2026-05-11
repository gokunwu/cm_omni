#!/usr/bin/env bash
set -euo pipefail

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 not found in PATH"
  exit 1
fi

OUT_ROOT="${1:-data/open_omni_converted}"

python3 scripts/30_download_and_convert_open_data.py \
  --out-root "${OUT_ROOT}" \
  --sources text wit commonvoice \
  --commonvoice-lang en \
  --max-text-per-source 200000 \
  --max-wit 100000 \
  --max-commonvoice 100000 \
  --val-ratio 0.01 \
  --download-images

echo "[ok] converted datasets under: ${OUT_ROOT}"
