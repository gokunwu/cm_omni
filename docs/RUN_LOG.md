# Run Log

## 2026-04-24

- 初始化仓库结构：`src/configs/tests/scripts/docs`
- 实现 Thinker-Talker、TMRoPE-like、block-wise encoder、streaming talker
- 实现 JSONL/WebDataset/Parquet loader 与 graceful fallback
- 实现 torchrun 训练脚本（stage1/stage2/stage3）
- 增加 FSDP/DeepSpeed Linux GPU 环境分支
- 增加 tiny CPU 单测与 smoke 脚本

后续建议在 Linux 多卡环境记录：
- 提交哈希
- 配置版本
- 吞吐（tokens/s）
- loss 曲线关键点
- 稳定性事件（OOM / NaN / 挂起）
