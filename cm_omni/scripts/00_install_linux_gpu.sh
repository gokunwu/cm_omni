#!/usr/bin/env bash
set -euo pipefail

echo "== CM-Omni Linux GPU environment installer =="
echo "This script will NOT download any model and will NOT start 3B training."

export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONUNBUFFERED=1

python -V

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "WARNING: nvidia-smi not found. This may be a CPU-only environment."
fi

if command -v apt-get >/dev/null 2>&1; then
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update
    apt-get install -y ffmpeg git git-lfs build-essential ninja-build pkg-config libsndfile1
  else
    echo "Non-root user: skip apt-get. Install ffmpeg/git/build-essential manually if missing."
  fi
else
  echo "apt-get not found, skip system package install."
fi

python -m pip install -U pip setuptools wheel

python - <<'PY'
import sys
try:
    import torch
    print("torch:", torch.__version__)
    print("cuda_available:", torch.cuda.is_available())
    print("cuda_version:", torch.version.cuda)
    if torch.cuda.is_available():
        print("gpu_count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"gpu_{i}:", torch.cuda.get_device_name(i))
except Exception as e:
    print("PyTorch import failed:", repr(e))
    sys.exit(10)
PY

# Keep torch as-is. Do not force reinstall torch because the base image may already contain a matched CUDA build.
python -m pip install -U accelerate transformers==4.52.3 datasets tokenizers sentencepiece pyyaml pytest rich tqdm numpy scipy pillow soundfile librosa opencv-python-headless einops safetensors

python -m pip install -U "qwen-omni-utils[decord]" || echo "WARNING: qwen-omni-utils[decord] install failed; retry manually if needed."
python -m pip install -U webdataset pyarrow pandas || echo "WARNING: webdataset/pyarrow install failed; install manually if needed."
python -m pip install -U deepspeed || echo "WARNING: deepspeed install failed; skip unless you need ZeRO training."

echo "== Done =="
echo "Next: bash scripts/02_cpu_tiny_smoke.sh"
