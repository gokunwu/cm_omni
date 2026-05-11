#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

OUT_ZIP="cm_omni_industrial_from_scratch_code.zip"
TMP_DIR="$(mktemp -d)"

cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

echo "[package] cleaning caches and run artifacts..."
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
rm -rf .pytest_cache outputs checkpoints

echo "[package] running static checks..."
bash scripts/01_static_check.sh

echo "[package] running tiny smoke test..."
bash scripts/02_cpu_tiny_smoke.sh

echo "[package] cleaning generated caches again before zipping..."
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
rm -rf .pytest_cache outputs checkpoints

echo "[package] staging files..."
mkdir -p "${TMP_DIR}/pkg"
cp -R src configs scripts tests docs "${TMP_DIR}/pkg/"

if [[ -f README.md ]]; then
  cp README.md "${TMP_DIR}/pkg/"
fi

while IFS= read -r -d '' req_file; do
  req_parent="$(dirname "${req_file}")"
  mkdir -p "${TMP_DIR}/pkg/${req_parent}"
  cp "${req_file}" "${TMP_DIR}/pkg/${req_file}"
done < <(find . -type f \( -name "requirements*.txt" -o -name "requirements*.in" \) -print0)

echo "[package] creating ${OUT_ZIP}..."
rm -f "${OUT_ZIP}"
(
  cd "${TMP_DIR}/pkg"
  zip -r "${ROOT_DIR}/${OUT_ZIP}" .
)

echo "[package] done: ${OUT_ZIP}"
