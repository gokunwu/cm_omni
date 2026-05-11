#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/16_validate_data_manifest.sh <manifest.yaml> [--strict-dependencies] [--data-root <path>]"
  exit 2
fi

MANIFEST="$1"
shift

python3 scripts/16_validate_data_manifest.py --manifest "${MANIFEST}" "$@"
