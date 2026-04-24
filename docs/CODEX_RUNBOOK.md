# CODEX Runbook

## 目标

在 Mac 上完成开发与验证（静态检查 + tiny CPU smoke test），并给出 Linux GPU 训练迁移路径。

## A. Mac 本地执行路径

1. 安装开发环境
```bash
bash scripts/00_install_mac_dev.sh
```

2. 静态检查 + 单测
```bash
bash scripts/01_static_check.sh
```

3. Tiny CPU smoke test（不下载大模型）
```bash
bash scripts/02_cpu_tiny_smoke.sh
```

4. 若只验证一次前向
```bash
python -m cm_omni.training.infer_debug --config configs/model_tiny_debug.yaml
```

## B. Linux 多卡迁移路径

1. 准备 Linux + CUDA + 多卡环境
2. 安装依赖（含 deepspeed / webdataset / pyarrow）
3. 按阶段启动：
```bash
bash scripts/10_train_text_linux_gpu.sh
bash scripts/11_train_omni_linux_gpu.sh
bash scripts/12_train_talker_linux_gpu.sh
```

4. 如需 128k 长上下文，合并 `configs/long_context_128k.yaml` 到主模型配置。

## C. 数据接入策略

1. 小规模调试：JSONL + `JSONLDataset`
2. 大规模 text/image：WebDataset shards
3. 大规模 audio/video：Parquet 特征
4. 依赖缺失时 loader 会 fallback，不会阻断本地代码联调

## D. 常见失败点排查

1. `webdataset` / `pandas` / `pyarrow` 缺失
- 现象：告警并返回空数据
- 处理：安装对应可选依赖

2. 非 Linux+CUDA 环境启用 FSDP/DeepSpeed
- 现象：自动降级
- 处理：在 GPU 服务器运行并检查 CUDA 可用

3. 训练脚本未通过 torchrun 启动
- 现象：单进程模式运行
- 处理：使用 `torchrun --nnodes ... --nproc_per_node ...`

## E. 产物打包

```bash
bash scripts/99_package_repo.sh
```

