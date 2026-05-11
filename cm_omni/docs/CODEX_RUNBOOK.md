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

5. 3B 实训前执行完整 preflight：
```bash
bash scripts/19_prepare_3b_preflight.sh
```

6. 工业化控制面预检（推荐）：
```bash
bash scripts/23_prepare_industrial_preflight.sh
```

7. S3 数据链路预检（扩数据前）：
```bash
CM_OMNI_S3_READER_CMD='aws s3 cp {url} -' \
bash scripts/24_validate_s3_access.sh \
  --url 's3://cm-omni/stage1-text/{000000..000010}.tar' \
  --skip-read
```

8. 离线数据治理（独立于在线训练治理）：
```bash
bash scripts/27_run_offline_data_governance.sh \
  --input-jsonl cm_omni_minimal_datasets/data/generated/stage2_omni_train.jsonl \
  --output-jsonl /tmp/stage2_omni_train_clean.jsonl \
  --profile configs/governance/offline_stage23_governance.yaml \
  --rejected-jsonl /tmp/stage2_omni_train_rejected.jsonl \
  --report-json /tmp/stage2_omni_train_offline_report.json
```

9. 一键准备治理后数据集（自动生成 manifest）：
```bash
bash scripts/28_prepare_governed_dataset.sh \
  --stage omni_pretrain \
  --train-input-jsonl cm_omni_minimal_datasets/data/generated/stage2_omni_train.jsonl \
  --eval-input-jsonl cm_omni_minimal_datasets/data/generated/stage2_omni_eval.jsonl \
  --profile configs/governance/offline_stage23_governance.yaml \
  --output-dir /tmp/stage2_governed_bundle \
  --manifest-output /tmp/stage2_governed_bundle_manifest.yaml \
  --required-fields text
```

## C. 数据接入策略

1. 小规模调试：JSONL + `JSONLDataset`
2. 大规模 text/image：WebDataset shards
3. 大规模 audio/video：Parquet 特征
4. 3B strict 模式使用 data manifest 校验（`configs/manifests/*.yaml`）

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

4. 3B readiness 校验失败
- 现象：`scripts/13_check_linux_gpu_readiness.sh` 报 tokenizer/codec/manifest/deepspeed 错误
- 处理：按错误逐项补资产与依赖，或先跑 `bash scripts/19_prepare_3b_preflight.sh`

5. 工业化 readiness 失败
- 现象：`scripts/21_check_industrial_readiness.sh` 报治理 profile / eval gate / license / state 错误
- 处理：
  - 先运行 `bash scripts/20_bootstrap_industrial_control_plane.sh --state-dir ops/state`
  - 检查 `configs/industrial/*.yaml`
  - 再重试 `bash scripts/21_check_industrial_readiness.sh --state-dir ops/state`

6. S3 数据路径在 readiness 阶段失败
- 现象：`S3 data paths detected but no S3 reader command is available`
- 处理：
  - 配置 `CM_OMNI_S3_READER_CMD='aws s3 cp {url} -'`（或 `s3cmd cat {url}`）
  - 或在训练节点安装 `awscli`/`s3cmd`
  - 先执行 `bash scripts/24_validate_s3_access.sh --url '<s3-url>' --skip-read`

## E. 产物打包

```bash
bash scripts/99_package_repo.sh
```
