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

## 2026-04-24 (Round-1 Local Validation, Mac CPU)

- 执行顺序：
  - `bash scripts/00_install_mac_dev.sh`
  - `bash scripts/01_static_check.sh`
  - `bash scripts/02_cpu_tiny_smoke.sh`
- 结果：
  - `00_install_mac_dev.sh` 首次因网络受限失败，提权后成功。
  - `01_static_check.sh` 通过（`ruff` + `mypy` + `pytest`）。
  - `pytest` 结果：`7 passed`。
  - `02_cpu_tiny_smoke.sh` 通过（`infer_debug` + stage1/2/3 各 2 step CPU smoke）。
- 约束符合性：
  - 未下载任何模型权重。
  - 未运行 3B 配置训练。
  - 未启动 FSDP/DeepSpeed 真实 GPU 训练。
- 备注：
  - 当前环境存在 `NumPy` 缺失告警（PyTorch warning），不影响本轮检查与 smoke 通过。
