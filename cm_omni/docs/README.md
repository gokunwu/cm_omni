# CM-Omni Industrial Training Repo (From Scratch)

一个 **Qwen2.5-Omni-3B 风格** 的原生多模态训练代码仓库，用于从随机初始化训练 Thinker-Talker 基座模型。

## 核心原则

- 不依赖官方 Qwen2.5-Omni 训练代码。
- 不做已有 3B 权重微调，而是从随机初始化开始。
- Mac 仅用于开发、静态检查、tiny CPU smoke test。
- Linux + CUDA + 多卡用于真实规模训练。
- 默认离线模式，禁止下载大模型权重。

## 主要能力（Qwen2.5-Omni 风格）

- Thinker-Talker 架构
- text/image/audio/video 多模态输入
- text 与 speech token 双输出
- block-wise audio/video encoder
- TMRoPE-like 音视频时间对齐位置编码
- streaming Talker decoder
- speech codec tokenizer / RVQ codec 接口
- WebDataset / Parquet 数据加载（本地缺依赖时 graceful fallback）
- 多节点 torchrun + FSDP / DeepSpeed ZeRO-3 配置
- 分模态 loss 监控
- 长上下文 RoPE scaling 配置

## 仓库结构

- `src/cm_omni/modeling/`: 模型结构与模块
- `src/cm_omni/data/`: 数据加载、预处理、collator、tokenizer
- `src/cm_omni/training/`: 三阶段训练脚本与分布式工具
- `src/cm_omni/data_governance/`: 独立数据治理目录（过滤/去重/PII/毒性/语义去重）
- `src/cm_omni/industrial/`: 工业控制面模块（数据生命周期/容错/性能/观测/门禁/合规/调度/发布）
- `configs/`: tiny / 3B / stage / long-context / DeepSpeed 配置
- `tests/`: CPU 单元测试
- `scripts/`: 安装、检查、smoke、Linux 训练、打包脚本
- `docs/`: 架构与执行文档

## 快速开始（Mac CPU）

```bash
bash scripts/00_install_mac_dev.sh
bash scripts/01_static_check.sh
bash scripts/02_cpu_tiny_smoke.sh
```

## 开源数据下载与转换（用于分阶段训练）

```bash
bash scripts/30_download_and_convert_open_data.sh data/open_omni_converted
bash scripts/31_apply_converted_data_to_stage_configs.sh data/open_omni_converted

# 先跑 stage1 短跑验证
bash scripts/32_start_stage_train.sh stage1

# 验证通过后再跑 stage2 / stage3
bash scripts/32_start_stage_train.sh stage2
bash scripts/32_start_stage_train.sh stage3
```

## 训练入口（Linux GPU）

```bash
bash scripts/10_train_text_linux_gpu.sh
bash scripts/11_train_omni_linux_gpu.sh
bash scripts/12_train_talker_linux_gpu.sh
```

## 3B 真实训练前置检查（推荐）

```bash
bash scripts/13_check_linux_gpu_readiness.sh configs/stage1_text_pretrain_3b.yaml text_pretrain
bash scripts/13_check_linux_gpu_readiness.sh configs/stage2_omni_pretrain_3b.yaml omni_pretrain
bash scripts/13_check_linux_gpu_readiness.sh configs/stage3_talker_3b.yaml talker
```

或一键执行完整 P0 preflight（tokenizer + codec + manifest + readiness）：

```bash
bash scripts/19_prepare_3b_preflight.sh
```

工业化预检（包含控制面 1-10 项）：

```bash
bash scripts/23_prepare_industrial_preflight.sh
```

S3 数据链路预检（扩集群/扩数据前强烈建议）：

```bash
# 仅校验 reader 命令链和 URL 展开
CM_OMNI_S3_READER_CMD='aws s3 cp {url} -' \
bash scripts/24_validate_s3_access.sh \
  --url 's3://cm-omni/stage1-text/{000000..000010}.tar' \
  --skip-read

# 单节点/多节点 stage1 S3 smoke（2 steps）
bash scripts/25_cluster_stage1_smoke_s3.sh \
  's3://cm-omni/stage1-text/{000000..000010}.tar'
```

单独校验 manifest：

```bash
bash scripts/16_validate_data_manifest.sh configs/manifests/stage1_text_pretrain_3b_manifest.yaml
bash scripts/16_validate_data_manifest.sh configs/manifests/stage2_omni_pretrain_3b_manifest.yaml
bash scripts/16_validate_data_manifest.sh configs/manifests/stage3_talker_3b_manifest.yaml
```

说明：
- 3B stage 配置已启用 `runtime.production_mode=true` 与 strict 依赖检查。
- strict 模式要求提供本地 HF tokenizer 目录（`runtime.tokenizer_path` 或 `--tokenizer-path`），不允许 simple tokenizer 文件。
- stage2/3 strict 模式要求配置 neural codec：`runtime.speech_codec_backend=hf_encodec` 且 `runtime.speech_codec_path` 指向本地 Encodec checkpoint 目录。
- 启用 raw media frontend 时需本地依赖：`Pillow + torchaudio + decord`。
- 3B strict 模式启用数据清单校验：`runtime.data_manifest_path` + `runtime.strict_data_manifest=true`。

## 本地 HF Tokenizer 构建

```bash
bash scripts/14_build_local_hf_tokenizer.sh \
  cm_omni_minimal_datasets/data/text_pretrain_train.jsonl
```

默认输出目录：`checkpoints/tokenizers/qwen25_omni_hf`  
该目录会包含 `tokenizer.json` 与 HF tokenizer 配置文件，可被 strict 模式直接使用。

## 本地 Neural Codec 目录初始化（hf_encodec）

```bash
python3 scripts/15_init_local_encodec_checkpoint.py \
  --output-dir checkpoints/codecs/encodec_24khz
```

说明：该脚本生成随机初始化的 Encodec 结构目录，用于联调与管线打通；真实训练建议替换为正式 codec 权重目录。

详细流程见 [CODEX_RUNBOOK.md](./CODEX_RUNBOOK.md)。

## 工业控制面脚本

```bash
# 初始化控制面状态
bash scripts/20_bootstrap_industrial_control_plane.sh --state-dir ops/state

# 校验工业化 readiness（治理 profile / eval gate / license / state files）
bash scripts/21_check_industrial_readiness.sh --state-dir ops/state

# 对 metrics summary 执行评测门禁
bash scripts/22_eval_gate_check.sh \
  --summary-json /path/to/metrics_summary.json \
  --gate configs/industrial/eval_gate_stage1.yaml

# 离线数据治理（独立于在线治理实现）
bash scripts/27_run_offline_data_governance.sh \
  --input-jsonl cm_omni_minimal_datasets/data/generated/stage2_omni_train.jsonl \
  --output-jsonl /tmp/stage2_omni_train_clean.jsonl \
  --profile configs/governance/offline_stage23_governance.yaml \
  --rejected-jsonl /tmp/stage2_omni_train_rejected.jsonl \
  --report-json /tmp/stage2_omni_train_offline_report.json

# 一键产出 clean train/eval + rejected + report + manifest
bash scripts/28_prepare_governed_dataset.sh \
  --stage omni_pretrain \
  --train-input-jsonl cm_omni_minimal_datasets/data/generated/stage2_omni_train.jsonl \
  --eval-input-jsonl cm_omni_minimal_datasets/data/generated/stage2_omni_eval.jsonl \
  --profile configs/governance/offline_stage23_governance.yaml \
  --output-dir /tmp/stage2_governed_bundle \
  --manifest-output /tmp/stage2_governed_bundle_manifest.yaml \
  --required-fields text
```

S3 reader 约定：
- 通过环境变量 `CM_OMNI_S3_READER_CMD` 指定（模板需包含 `{url}`），例如：
  - `aws s3 cp {url} -`
  - `s3cmd cat {url}`
- 若未配置该变量，代码会自动尝试发现 `aws`/`s3cmd`。
