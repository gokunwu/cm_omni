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

## 2026-04-24 (Engineering Hardening + Re-Validation)

- 工程加固项：
  - Linux GPU 启动脚本（`10/11/12`）新增 `torchrun` 检查与 `CUDA` 可用性硬检查。
  - Linux GPU 启动脚本增加可覆盖参数：
    - 环境变量：`MODEL_CONFIG`、`DEEPSPEED_CONFIG`、`STEPS`、`*_LEN`、`MICRO_BATCH_SIZE`。
    - 命令行透传：支持在脚本末尾附加训练参数覆盖默认值。
  - `train_omni_pretrain.py` / `train_talker.py` 增加 `--save-every` 与 `--save-dir`。
  - 新增自动化测试：
    - `tests/test_entrypoints_help.py`（训练/调试入口 `--help` 可用性）
    - `tests/test_configs_parse.py`（全量配置解析与关键字段校验）
  - 文档补强：
    - `docs/ARCHITECTURE.md`：补齐 Thinker/Talker/Encoder/TMRoPE/block-wise/speech codec 关系链。
    - `docs/DATA_FORMAT.md`：补齐 text/image/audio/video/talker 数据样例。
    - `docs/GPU_DEPLOYMENT.md`：补齐 Mac -> Linux 迁移执行命令与阶段启动命令。

- 回归执行：
  - `bash scripts/01_static_check.sh` -> 通过（`12 passed`）。
  - `bash scripts/02_cpu_tiny_smoke.sh` -> 通过（tiny infer + stage1/2/3 smoke）。

- 备注：
  - 仍有 `NumPy` 缺失 warning，不影响当前静态检查与 tiny CPU smoke 结果。
