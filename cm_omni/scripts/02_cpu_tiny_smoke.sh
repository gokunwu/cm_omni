#!/usr/bin/env bash
set -euo pipefail

echo "== CM-Omni tiny smoke test =="
echo "This script will NOT load Qwen2.5-Omni-3B and will NOT start real training."

export CM_OMNI_DEV_MODE=${CM_OMNI_DEV_MODE:-gpu_tiny_only}
export CM_OMNI_DISABLE_MODEL_DOWNLOAD=1
export CM_OMNI_DISABLE_GPU_TEST=${CM_OMNI_DISABLE_GPU_TEST:-0}
export PYTHONUNBUFFERED=1

python - <<'PY'
import os, sys, platform
print("python:", sys.version)
print("platform:", platform.platform())
print("CM_OMNI_DEV_MODE:", os.environ.get("CM_OMNI_DEV_MODE"))
PY

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("cuda_version:", torch.version.cuda)
if torch.cuda.is_available():
    print("gpu_count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f"gpu_{i}:", torch.cuda.get_device_name(i))
    x = torch.randn(2, 3, device="cuda")
    y = x @ x.T
    torch.cuda.synchronize()
    print("cuda_tensor_test:", tuple(y.shape), float(y.mean().detach().cpu()))
else:
    x = torch.randn(2, 3)
    y = x @ x.T
    print("cpu_tensor_test:", tuple(y.shape), float(y.mean()))
PY

python - <<'PY'
import sys
from pathlib import Path
root = Path.cwd()
src = root / "src"
if src.exists():
    sys.path.insert(0, str(src))
    print("added src to sys.path:", src)
else:
    print("WARNING: src directory not found; only running generic tests.")

mods = [
    "cm_omni.modeling.tmrope",
    "cm_omni.modeling.blockwise",
    "cm_omni.modeling.streaming_talker",
    "cm_omni.data.collators",
]
for m in mods:
    try:
        __import__(m)
        print("import OK:", m)
    except Exception as e:
        print("import SKIP/FAIL:", m, repr(e))
PY

if [ -d tests ]; then
  python -m pytest -q tests || {
    echo "Pytest failed. This usually means generated code needs Codex repair."
    exit 20
  }
else
  echo "No tests/ directory found; skip pytest."
fi

for f in \
  src/cm_omni/training/train_text_pretrain.py \
  src/cm_omni/training/train_omni_pretrain.py \
  src/cm_omni/training/train_talker.py \
  src/cm_omni/training/train_omni_industrial.py \
  src/cm_omni/training/train_talker_industrial.py
do
  if [ -f "$f" ]; then
    echo "Checking --help for $f"
    python "$f" --help >/tmp/cm_omni_help.txt 2>&1 || echo "WARNING: --help failed for $f; ask Codex to repair CLI parsing."
  fi
done

echo "== Tiny smoke test finished =="
