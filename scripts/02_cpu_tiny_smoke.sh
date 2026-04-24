#!/usr/bin/env bash
set -euo pipefail

if [[ -d .venv ]]; then
  source .venv/bin/activate
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CM_OMNI_ALLOW_MODEL_DOWNLOAD=0

python -m cm_omni.training.infer_debug --config configs/model_tiny_debug.yaml --batch-size 1 --text-len 8 --image-len 2 --audio-len 8 --video-len 4
python -m cm_omni.training.train_text_pretrain --config configs/model_tiny_debug.yaml --steps 2 --batch-size 2 --seq-len 16 --log-every 1
python -m cm_omni.training.train_omni_pretrain --config configs/model_tiny_debug.yaml --steps 2 --batch-size 1 --text-len 8 --image-len 2 --audio-len 8 --video-len 4 --log-every 1
python -m cm_omni.training.train_talker --config configs/model_tiny_debug.yaml --steps 2 --batch-size 2 --seq-len 12 --log-every 1
