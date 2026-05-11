#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/32_start_stage_train.sh stage1
#   bash scripts/32_start_stage_train.sh stage2
#   bash scripts/32_start_stage_train.sh stage3
#   bash scripts/32_start_stage_train.sh all
#
# Optional env overrides (examples):
#   NPROC_PER_NODE=8 NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29500
#   STAGE1_STEPS=20000 STAGE2_STEPS=30000 STAGE3_STEPS=10000
#   STAGE2_TARGET_TOKENS_PER_STEP=2097152

STAGE="${1:-all}"

if ! command -v torchrun >/dev/null 2>&1; then
  echo "torchrun not found in PATH"
  exit 1
fi

: "${NNODES:=1}"
: "${NODE_RANK:=0}"
: "${MASTER_ADDR:=127.0.0.1}"
: "${MASTER_PORT:=29500}"

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  NPROC_PER_NODE="$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')"
fi

RUN_COMMON=(
  --nnodes "${NNODES}"
  --nproc_per_node "${NPROC_PER_NODE}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

run_stage1() {
  : "${STAGE1_CONFIG:=configs/stage1_text_pretrain_3b.yaml}"
  : "${STAGE1_STEPS:=20000}"
  : "${STAGE1_BATCH_SIZE:=1}"
  : "${STAGE1_SEQ_LEN:=4096}"
  : "${STAGE1_EVAL_EVERY:=500}"
  : "${STAGE1_SAVE_EVERY:=500}"
  : "${STAGE1_TARGET_TOKENS_PER_STEP:=0}"

  torchrun "${RUN_COMMON[@]}" \
    -m cm_omni.training.train_text_pretrain \
    --config "${STAGE1_CONFIG}" \
    --steps "${STAGE1_STEPS}" \
    --batch-size "${STAGE1_BATCH_SIZE}" \
    --seq-len "${STAGE1_SEQ_LEN}" \
    --eval-every "${STAGE1_EVAL_EVERY}" \
    --save-every "${STAGE1_SAVE_EVERY}" \
    --gradient-checkpointing \
    --attention-backend flash \
    --no-decay-for-bias-and-norm \
    --lr-schedule-unit tokens \
    --target-tokens-per-step "${STAGE1_TARGET_TOKENS_PER_STEP}" \
    --profile-steps \
    --log-grad-stats \
    --async-checkpoint \
    --pack-text-sequences \
    --pin-memory \
    --persistent-workers \
    --prefetch-factor 4
}

run_stage2() {
  : "${STAGE2_CONFIG:=configs/stage2_omni_pretrain_3b.yaml}"
  : "${STAGE2_DEEPSPEED_CONFIG:=configs/deepspeed_zero3_bf16.json}"
  : "${STAGE2_STEPS:=30000}"
  : "${STAGE2_BATCH_SIZE:=1}"
  : "${STAGE2_TEXT_LEN:=4096}"
  : "${STAGE2_IMAGE_LEN:=64}"
  : "${STAGE2_AUDIO_LEN:=2048}"
  : "${STAGE2_VIDEO_LEN:=1024}"
  : "${STAGE2_EVAL_EVERY:=500}"
  : "${STAGE2_SAVE_EVERY:=500}"
  : "${STAGE2_TARGET_TOKENS_PER_STEP:=0}"

  torchrun "${RUN_COMMON[@]}" \
    -m cm_omni.training.train_omni_pretrain \
    --config "${STAGE2_CONFIG}" \
    --deepspeed-config "${STAGE2_DEEPSPEED_CONFIG}" \
    --use-deepspeed \
    --steps "${STAGE2_STEPS}" \
    --batch-size "${STAGE2_BATCH_SIZE}" \
    --text-len "${STAGE2_TEXT_LEN}" \
    --image-len "${STAGE2_IMAGE_LEN}" \
    --audio-len "${STAGE2_AUDIO_LEN}" \
    --video-len "${STAGE2_VIDEO_LEN}" \
    --eval-every "${STAGE2_EVAL_EVERY}" \
    --save-every "${STAGE2_SAVE_EVERY}" \
    --gradient-checkpointing \
    --attention-backend flash \
    --no-decay-for-bias-and-norm \
    --lr-schedule-unit tokens \
    --target-tokens-per-step "${STAGE2_TARGET_TOKENS_PER_STEP}" \
    --profile-steps \
    --log-grad-stats \
    --async-checkpoint \
    --pin-memory \
    --persistent-workers \
    --prefetch-factor 4
}

run_stage3() {
  : "${STAGE3_CONFIG:=configs/stage3_talker_3b.yaml}"
  : "${STAGE3_DEEPSPEED_CONFIG:=configs/deepspeed_zero3_bf16.json}"
  : "${STAGE3_STEPS:=10000}"
  : "${STAGE3_BATCH_SIZE:=1}"
  : "${STAGE3_SEQ_LEN:=4096}"
  : "${STAGE3_EVAL_EVERY:=500}"
  : "${STAGE3_SAVE_EVERY:=500}"
  : "${STAGE3_TARGET_TOKENS_PER_STEP:=0}"

  torchrun "${RUN_COMMON[@]}" \
    -m cm_omni.training.train_talker \
    --config "${STAGE3_CONFIG}" \
    --deepspeed-config "${STAGE3_DEEPSPEED_CONFIG}" \
    --use-deepspeed \
    --steps "${STAGE3_STEPS}" \
    --batch-size "${STAGE3_BATCH_SIZE}" \
    --seq-len "${STAGE3_SEQ_LEN}" \
    --eval-every "${STAGE3_EVAL_EVERY}" \
    --save-every "${STAGE3_SAVE_EVERY}" \
    --gradient-checkpointing \
    --attention-backend flash \
    --no-decay-for-bias-and-norm \
    --lr-schedule-unit tokens \
    --target-tokens-per-step "${STAGE3_TARGET_TOKENS_PER_STEP}" \
    --profile-steps \
    --log-grad-stats \
    --async-checkpoint \
    --pin-memory \
    --persistent-workers \
    --prefetch-factor 4
}

case "${STAGE}" in
  stage1)
    run_stage1
    ;;
  stage2)
    run_stage2
    ;;
  stage3)
    run_stage3
    ;;
  all)
    run_stage1
    run_stage2
    run_stage3
    ;;
  *)
    echo "Unknown stage: ${STAGE}. Use one of: stage1|stage2|stage3|all"
    exit 1
    ;;
esac

