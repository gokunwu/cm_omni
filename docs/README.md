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

## 训练入口（Linux GPU）

```bash
bash scripts/10_train_text_linux_gpu.sh
bash scripts/11_train_omni_linux_gpu.sh
bash scripts/12_train_talker_linux_gpu.sh
```

详细流程见 [CODEX_RUNBOOK.md](./CODEX_RUNBOOK.md)。
