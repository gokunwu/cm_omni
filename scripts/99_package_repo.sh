#!/usr/bin/env bash
set -euo pipefail

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="cm-omni-industrial_${STAMP}.tar.gz"

tar \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='.mypy_cache' \
  --exclude='.ruff_cache' \
  --exclude='checkpoints' \
  --exclude='artifacts' \
  -czf "${OUT}" .

echo "Packed ${OUT}"
