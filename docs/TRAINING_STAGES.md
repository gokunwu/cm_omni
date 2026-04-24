# Training Stages

## Stage 1: Text Pretrain

入口：`cm_omni.training.train_text_pretrain`

目标：
- 建立稳定的文本自回归能力
- 验证 Thinker 主干训练稳定性

配置参考：
- `configs/model_3b_qwen25_omni_style.yaml`
- `configs/stage1_text_pretrain_3b.yaml`

## Stage 2: Omni Pretrain

入口：`cm_omni.training.train_omni_pretrain`

目标：
- 融合 text/image/audio/video
- 同时优化 text loss 与 speech loss

配置参考：
- `configs/stage2_omni_pretrain_3b.yaml`
- `configs/deepspeed_zero3_bf16.json`

## Stage 3: Talker Specialization

入口：`cm_omni.training.train_talker`

目标：
- 强化 streaming talker 路径
- 对 speech token 生成路径做专项优化

配置参考：
- `configs/stage3_talker_3b.yaml`

## Long Context

使用 `configs/long_context_128k.yaml` 作为 overlay：
- `max_position_embeddings: 131072`
- `rope_scaling.enabled: true`

