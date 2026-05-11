# Industrial Gap Closure (1-10)

## 1) 数据生产链路（版本冻结/回滚/血缘）
- 模块：`src/cm_omni/industrial/data_lifecycle.py`
- 能力：`register_snapshot / freeze_snapshot / rollback / lineage`
- S3 数据读取链路：
  - `src/cm_omni/data/s3_io.py`
  - `scripts/24_validate_s3_access.sh`
  - `scripts/25_cluster_stage1_smoke_s3.sh`

## 2) 数据治理增强（PII/毒性/语义去重）
- 目录：`src/cm_omni/data_governance/`
- 核心：
  - `core.py`：主治理 pipeline（过滤/去重/采样/报告）
  - `advanced.py`：`detect_pii_spans / toxicity_score / drop_semantic_duplicates`
  - `offline/pipeline.py`：离线治理 pipeline（独立实现，不依赖在线 `core.py`）
- 离线执行脚本：
  - `scripts/27_run_offline_data_governance.sh`
  - `scripts/28_prepare_governed_dataset.sh`（一键产出 clean train/eval + manifest）
- 兼容层：`src/cm_omni/training/data_governance.py`

## 3) 多机容错与恢复
- 模块：`src/cm_omni/industrial/fault_tolerance.py`
- 能力：heartbeat、stale 检测、resume plan

## 4) 分布式性能调优
- 模块：`src/cm_omni/industrial/performance.py`
- 能力：effective tokens、grad accum 推荐、micro-batch 建议

## 5) Checkpoint 可靠性
- 文件：`src/cm_omni/training/checkpointing.py`
- 增强：原子写入（tmp->replace）+ `*.sha256` 校验

## 6) 观测与告警
- 模块：`src/cm_omni/industrial/observability.py`
- 配置：`configs/industrial/alerts.yaml`

## 7) 评测门禁
- 模块：`src/cm_omni/industrial/eval_gate.py`
- 配置：`configs/industrial/eval_gate_stage{1,2,3}.yaml`
- 脚本：`scripts/22_eval_gate_check.sh`

## 8) 安全与合规
- 模块：`src/cm_omni/industrial/compliance.py`
- 配置：`configs/industrial/data_license_manifest.yaml`

## 9) 训练编排与调度
- 模块：`src/cm_omni/industrial/scheduler.py`
- 持久化状态：`ops/state/job_queue.json`

## 10) 发布链路（注册/推广/回滚）
- 模块：`src/cm_omni/industrial/release.py`
- 持久化状态：`ops/state/release_registry.json`

## 一键执行
```bash
bash scripts/23_prepare_industrial_preflight.sh
```
