# GPU Deployment

## 1. 环境要求

- OS: Linux
- CUDA: 可用
- 多卡通信: NCCL
- 启动器: `torchrun`

## 2. 本仓库的环境分支行为

- `fsdp_utils.is_linux_gpu_env()`:
  - 仅 Linux + CUDA 返回 `true`
  - 否则自动降级为普通 PyTorch
- `deepspeed_utils.can_enable_deepspeed()`:
  - 仅 Linux + CUDA + 已安装 `deepspeed` 时启用
  - 否则自动降级

## 3. 典型启动方式

```bash
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 \
  bash scripts/11_train_omni_linux_gpu.sh
```

## 4. 从 Mac 迁移到 GPU 服务器（执行命令）

1. 在 Mac 本地完成：
- `bash scripts/01_static_check.sh`
- `bash scripts/02_cpu_tiny_smoke.sh`
- `bash scripts/99_package_repo.sh`

2. 在 Linux 服务器解包并安装：

```bash
tar -xzf cm-omni-industrial_*.tar.gz
cd cm-omni-industrial
bash scripts/00_install_mac_dev.sh
```

3. 多卡训练命令（按阶段）：

```bash
NNODES=1 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 \
  bash scripts/10_train_text_linux_gpu.sh

NNODES=1 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 \
  bash scripts/11_train_omni_linux_gpu.sh

NNODES=1 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 \
  bash scripts/12_train_talker_linux_gpu.sh
```

4. 路径参数覆盖（示例）：

```bash
MODEL_CONFIG=configs/model_3b_qwen25_omni_style.yaml \
DEEPSPEED_CONFIG=configs/deepspeed_zero3_bf16.json \
  bash scripts/11_train_omni_linux_gpu.sh --steps 100 --batch-size 1
```

## 5. 离线策略

训练脚本默认设置：
- `HF_HUB_OFFLINE=1`
- `TRANSFORMERS_OFFLINE=1`
- `CM_OMNI_ALLOW_MODEL_DOWNLOAD=0`

用于确保不会在训练过程中自动下载外部大模型权重。
