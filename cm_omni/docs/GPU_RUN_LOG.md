# GPU Smoke Test Run Log

## 2026-04-25 (UTC)

Scope: Linux GPU server smoke test only. No large-model download. No 3B real training.

### 1) `nvidia-smi`
- Status: PASS
- Driver: `570.86.10`
- Reported CUDA Version: `12.8`
- GPU: `Quadro RTX 8000` x1
- Memory: `49152 MiB` total

### 2) `torch.cuda.is_available()`
- Status: PASS
- `torch.cuda.is_available()`: `True`
- `torch.cuda.device_count()`: `1`

### 3) CUDA / PyTorch / NCCL / torchrun
- Status: PASS
- Python: `3.10.20`
- PyTorch: `2.11.0+cu128`
- `torch.version.cuda`: `12.8`
- NCCL available: `True`
- cuDNN enabled/version: `True / 91900`
- `torchrun` path: `/venv/qwen25_omni/bin/torchrun`
- `torchrun --help`: executable

### 4) Single-GPU tiny model forward
- Status: PASS
- Model: tiny MLP (`Linear(512,1024) -> GELU -> Linear(1024,512)`)
- Device: `cuda:0`
- Output shape/dtype: `(32, 512) / torch.float32`
- Forward latency: `~0.158 ms`

### 5) Multi-GPU torchrun tiny DDP/FSDP smoke
- Machine GPU count: `1`
- Dual-card test: SKIPPED (not applicable on current host)
- Executed fallback: `torchrun --nproc_per_node=1` DDP + FSDP smoke
- DDP result: PASS (`loss=2.694988`)
- FSDP result: PASS (`loss=2.795087`)

### Notes
- FSDP warning with world size 1 is expected: switches to `NO_SHARD`.
- No environment repair required in this run (all smoke checks passed).

## 2026-04-25 (UTC) - Single GPU Reduced-Scale Run

Requested action: run option 2 (single-card reduced scale) instead of 3B full training on this host.

### Command
- `MODEL_CONFIG=configs/model_tiny_debug.yaml NPROC_PER_NODE=1 STEPS=50 MICRO_BATCH_SIZE=8 SEQ_LEN=256 bash scripts/10_train_text_linux_gpu.sh`

### Result
- Status: PASS
- Completed: `[stage1] done`
- Logged loss trend:
  - step 5: `5.6469`
  - step 10: `5.5368`
  - step 15: `5.4320`
  - step 20: `5.3202`
  - step 25: `5.2082`
  - step 30: `5.1100`
  - step 35: `4.9625`
  - step 40: `4.8448`
  - step 45: `4.6940`
  - step 50: `4.5548`

### Known warnings
- FSDP with world size 1 warns and switches to `NO_SHARD` (expected).
- Autograd stream mismatch warning observed in this runtime; training still completed successfully.

## 2026-04-25 (UTC) - Stage1/2/3 Tiny Early-Stop + Summary Smoke

Scope: execute item 1+2 together (metrics summary aggregation + early stopping), still tiny-only GPU smoke, no 3B real training.

### Command
- `/bin/bash -lc "rm -rf /tmp/cm_early_stage1 /tmp/cm_early_stage2 /tmp/cm_early_stage3 && CM_OMNI_MINIMAL_DATA_FALLBACK=1 STEPS=6 bash scripts/10_train_text_linux_gpu_tiny.sh --log-every 1 --eval-every 1 --eval-max-batches 1 --save-every 1 --save-dir /tmp/cm_early_stage1 --early-stop-patience 1 --early-stop-min-delta 1000 && CM_OMNI_MINIMAL_DATA_FALLBACK=1 STEPS=6 bash scripts/11_train_omni_linux_gpu_tiny.sh --log-every 1 --eval-every 1 --eval-max-batches 1 --save-every 1 --save-dir /tmp/cm_early_stage2 --early-stop-patience 1 --early-stop-min-delta 1000 && CM_OMNI_MINIMAL_DATA_FALLBACK=1 STEPS=6 bash scripts/12_train_talker_linux_gpu_tiny.sh --log-every 1 --eval-every 1 --eval-max-batches 1 --save-every 1 --save-dir /tmp/cm_early_stage3 --early-stop-patience 1 --early-stop-min-delta 1000"`

### Result
- Status: PASS
- Stage1: early-stopped at step `2` (`patience=1`), summary generated.
- Stage2: early-stopped at step `2` (`patience=1`), summary generated.
- Stage3: early-stopped at step `2` (`patience=1`), summary generated.

### Artifacts
- Stage1: `/tmp/cm_early_stage1/{metrics.jsonl,metrics_summary.json,metrics_summary.md,best.pt,latest.pt,step_1.pt,step_2.pt}`
- Stage2: `/tmp/cm_early_stage2/{metrics.jsonl,metrics_summary.json,metrics_summary.md,best.pt,latest.pt,step_1.pt,step_2.pt}`
- Stage3: `/tmp/cm_early_stage3/{metrics.jsonl,metrics_summary.json,metrics_summary.md,best.pt,latest.pt,step_1.pt,step_2.pt}`

### Notes
- This run intentionally used a very large `--early-stop-min-delta=1000` to force deterministic no-improvement detection after first eval.
- No large-model download and no 3B real training were executed.

## 2026-04-25 (UTC) - Production Readiness Gate + Strict Mode

Scope: tighten gaps to full Qwen2.5-Omni-style from-scratch goal by adding strict production checks before real 3B runs.

### Changes validated
- Added preflight checker: `python -m cm_omni.training.readiness_check`
- Added script wrapper: `scripts/13_check_linux_gpu_readiness.sh`
- Linux stage launchers now run readiness check before `torchrun` by default (`RUN_READINESS_CHECK=1`)
- 3B stage configs now enable:
  - `runtime.production_mode: true`
  - `runtime.strict_tokenizer: true`
  - `runtime.strict_dependencies: true`
- Data pipeline strict behavior:
  - production mode disables minimal dataset fallback
  - strict tokenizer requires explicit local HF tokenizer directory
  - strict dependencies fail fast when parquet/webdataset deps are missing

### Commands + results
- `pytest -q tests`
  - PASS (`32 passed`)
- `CM_OMNI_MINIMAL_DATA_FALLBACK=1 STEPS=1 bash scripts/10_train_text_linux_gpu_tiny.sh ... && ...11... && ...12...`
  - PASS (all three stages completed 1-step tiny smoke, readiness check passed for tiny config)
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage1_text_pretrain_3b.yaml text_pretrain`
  - FAIL as expected in strict mode:
    - `strict tokenizer mode enabled but runtime.tokenizer_path is empty`

### Notes
- This is expected and intended: 3B strict config now blocks accidental long-run launch without real tokenizer assets configured.

## 2026-04-25 (UTC) - Gap Closure for Goal 1/2/3 (Tokenizer + Neural Codec + Raw Frontend)

Scope: implement requested items 1/2/3 and validate integration without launching 3B long training.

### Implemented
- Item 1 (Tokenizer):
  - Added local HF tokenizer builder:
    - `scripts/14_build_local_hf_tokenizer.py`
    - `scripts/14_build_local_hf_tokenizer.sh`
  - Built tokenizer assets at:
    - `checkpoints/tokenizers/qwen25_omni_hf`
  - 3B stage configs now use:
    - `runtime.tokenizer_path: checkpoints/tokenizers/qwen25_omni_hf`
- Item 2 (Neural Codec):
  - Added neural codec backend support in training pipeline:
    - `hf_encodec` backend via local HF checkpoint loading
  - Added local checkpoint initializer:
    - `scripts/15_init_local_encodec_checkpoint.py`
  - Initialized local codec assets:
    - `checkpoints/codecs/encodec_24khz`
- Item 3 (Raw multimodal frontend):
  - Added raw media frontend module:
    - image path -> feature sequence (PIL)
    - audio path -> log-mel feature sequence (torchaudio with soundfile/librosa fallback)
    - video path -> frame features (decord)
  - Data pipeline now supports:
    - `runtime.enable_raw_media_frontend`
    - `runtime.strict_media_frontend`
    - auto speech label generation from audio path via codec when labels are absent

### Commands + results
- `pytest -q tests`
  - PASS (`38 passed`)
- `CM_OMNI_MINIMAL_DATA_FALLBACK=1 STEPS=1 bash scripts/10_train_text_linux_gpu_tiny.sh ... && ...11... && ...12...`
  - PASS (all three stages tiny smoke passed)
- `bash scripts/14_build_local_hf_tokenizer.sh cm_omni_minimal_datasets/data/text_pretrain_train.jsonl`
  - PASS (`[tokenizer] saved HF tokenizer to checkpoints/tokenizers/qwen25_omni_hf`)
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage1_text_pretrain_3b.yaml text_pretrain`
  - PASS
- `python3 scripts/15_init_local_encodec_checkpoint.py --output-dir checkpoints/codecs/encodec_24khz`
  - PASS (`[codec] saved random-init hf_encodec checkpoint ...`)
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage2_omni_pretrain_3b.yaml omni_pretrain`
  - FAIL (`parallel.deepspeed_zero3=true but deepspeed is not importable`)
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage3_talker_3b.yaml talker`
  - FAIL (`parallel.deepspeed_zero3=true but deepspeed is not importable`)

### Notes
- After closing tokenizer/codec/frontend gaps, current remaining hard blocker for stage2/3 strict readiness on this host is `deepspeed` missing in environment.

## 2026-04-25 (UTC) - Deepspeed Install + Final Strict Readiness PASS

Scope: clear remaining blocker (`deepspeed`) and re-validate all three 3B stage readiness checks.

### Commands + results
- `python3 -m pip install deepspeed`
  - PASS (`deepspeed-0.18.9` installed)
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage1_text_pretrain_3b.yaml text_pretrain`
  - PASS
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage2_omni_pretrain_3b.yaml omni_pretrain`
  - PASS
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage3_talker_3b.yaml talker`
  - PASS

### Tiny smoke after deepspeed install
- Command:
  - `CM_OMNI_MINIMAL_DATA_FALLBACK=1 STEPS=1 bash scripts/10_train_text_linux_gpu_tiny.sh ... && ...11... && ...12...`
- Result:
  - PASS (stage1/2/3 all complete)
- Notes:
  - stage2/3 with tiny settings trigger DeepSpeed batch assertion mismatch against configured `train_batch_size`.
  - training code now catches DeepSpeed init failure and auto-falls back to plain PyTorch for tiny smoke runs.

## 2026-04-25 (UTC) - P0 Preflight Pipeline (Manifest-Integrated)

Scope: add and validate one-command 3B preflight covering tokenizer assets, codec assets, data manifests, and stage readiness.

### Added
- `src/cm_omni/training/data_manifest.py` (manifest validation library)
- `scripts/16_validate_data_manifest.py`
- `scripts/16_validate_data_manifest.sh`
- `scripts/19_prepare_3b_preflight.sh`
- `configs/manifests/stage1_text_pretrain_3b_manifest.yaml`
- `configs/manifests/stage2_omni_pretrain_3b_manifest.yaml`
- `configs/manifests/stage3_talker_3b_manifest.yaml`
- stage runtime fields:
  - `runtime.data_manifest_path`
  - `runtime.strict_data_manifest`
- readiness check now validates manifest when configured.

### Commands + results
- `pytest -q tests`
  - PASS (`42 passed`)
- `bash scripts/19_prepare_3b_preflight.sh`
  - PASS
  - tokenizer build: PASS
  - codec init: PASS
  - manifest checks (3 stages): PASS
  - readiness checks (3 stages): PASS
- post-change tiny smoke:
  - `CM_OMNI_MINIMAL_DATA_FALLBACK=1 STEPS=1 bash scripts/10_train_text_linux_gpu_tiny.sh ... && ...11... && ...12...`
  - PASS (stage1/2/3 completed)

## 2026-04-25 (UTC) - Replace Item 2 with Official Encodec Weights

Scope: replace random-init codec checkpoint with official `facebook/encodec_24khz` weights.

### Commands + results
- `python3 scripts/17_replace_encodec_with_official.py --model-id facebook/encodec_24khz --output-dir checkpoints/codecs/encodec_24khz`
  - PASS
  - previous random-init checkpoint backed up to:
    - `checkpoints/codecs/encodec_24khz.bak_random_init`
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage2_omni_pretrain_3b.yaml omni_pretrain`
  - PASS
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage3_talker_3b.yaml talker`
  - PASS
- codec runtime smoke:
  - built `hf_encodec` codec from replaced checkpoint and encoded 1-second waveform
  - output tokens shape: `(1, 75, 8)`

## 2026-04-25 (UTC) - Data Governance Rollout (Production Strict Mode)

Scope: implement and launch data governance layer in data pipeline + readiness gate for all 3B stages.

### Implemented
- New governance module:
  - `src/cm_omni/training/data_governance.py`
  - capabilities:
    - profile load/validate (`yaml`)
    - record-level filtering (`required_any_fields`, text length, quality score)
    - dedup (configurable fields)
    - sampling cap (`max_records`, shuffle, seed)
    - governance report output (`data_governance_<stage>_<split>.json`)
- Data pipeline integration:
  - `src/cm_omni/training/data_pipeline.py`
  - `build_stage_dataloader(...)` now applies governance before tokenizer/sample build when enabled.
- Strict readiness integration:
  - `src/cm_omni/training/readiness_check.py`
  - validates governance profile in preflight; strict mode now fails when profile path is missing/invalid.
- Governance profiles added:
  - `configs/governance/stage1_text_pretrain_3b_governance.yaml`
  - `configs/governance/stage2_omni_pretrain_3b_governance.yaml`
  - `configs/governance/stage3_talker_3b_governance.yaml`
- 3B stage configs wired to strict governance:
  - `runtime.enable_data_governance: true`
  - `runtime.strict_data_governance: true`
  - `runtime.data_governance_profile_path: ...`
  - `runtime.data_governance_report_dir: logs/data_governance`

### Commands + results
- `pytest -q tests`
  - PASS (`46 passed, 15 warnings`)
- `bash scripts/19_prepare_3b_preflight.sh`
  - PASS
  - manifest checks (3 stages): PASS
  - readiness checks (3 stages, with governance validation): PASS

### Notes
- This rollout is governance-on + strict-ready for stage1/2/3 configs.
- No 3B long training was launched in this step.

## 2026-04-25 (UTC) - Preflight Codec Overwrite Guard + Official Codec Restore

Scope: prevent preflight from overwriting official Encodec weights with random-init checkpoint.

### Implemented
- Updated `scripts/19_prepare_3b_preflight.sh`:
  - added `FORCE_INIT_CODEC` (default `0`)
  - when codec checkpoint already exists, preflight now skips random init by default

### Commands + results
- `python3 scripts/17_replace_encodec_with_official.py --model-id facebook/encodec_24khz --output-dir checkpoints/codecs/encodec_24khz`
  - PASS (official checkpoint restored)
- `bash scripts/19_prepare_3b_preflight.sh`
  - PASS
  - codec step now reports:
    - `codec checkpoint exists, skip random init (set FORCE_INIT_CODEC=1 to overwrite)`
  - readiness checks for stage1/2/3: PASS

## 2026-04-25 (UTC) - Industrial Gap Closure (1-10) + Governance Directory Split

Scope: implement requested industrial control-plane modules for gaps 1-10 and split data governance into dedicated directory.

### Implemented
- Data governance moved to dedicated package:
  - `src/cm_omni/data_governance/{core.py,advanced.py,__init__.py}`
  - compatibility export kept in `src/cm_omni/training/data_governance.py`
- Industrial control-plane modules:
  - `src/cm_omni/industrial/data_lifecycle.py`
  - `src/cm_omni/industrial/fault_tolerance.py`
  - `src/cm_omni/industrial/performance.py`
  - `src/cm_omni/industrial/observability.py`
  - `src/cm_omni/industrial/eval_gate.py`
  - `src/cm_omni/industrial/compliance.py`
  - `src/cm_omni/industrial/scheduler.py`
  - `src/cm_omni/industrial/release.py`
- Checkpoint reliability upgrade:
  - `src/cm_omni/training/checkpointing.py`
  - atomic write + `*.sha256` integrity sidecar verification
- New industrial configs/scripts:
  - `configs/industrial/*.yaml`
  - `scripts/20_bootstrap_industrial_control_plane.sh`
  - `scripts/21_check_industrial_readiness.sh`
  - `scripts/22_eval_gate_check.sh`
  - `scripts/23_prepare_industrial_preflight.sh`

### Commands + results
- `pytest -q tests/test_data_governance.py tests/test_checkpointing_resume.py tests/test_industrial_control_plane.py`
  - PASS (`16 passed`)
- `pytest -q tests`
  - PASS (`56 passed, 15 warnings`)
- `bash scripts/20_bootstrap_industrial_control_plane.sh --state-dir ops/state`
  - PASS
- `bash scripts/21_check_industrial_readiness.sh --state-dir ops/state`
  - PASS
- `bash scripts/23_prepare_industrial_preflight.sh`
  - PASS (core preflight + industrial readiness all passed)

## 2026-04-25 (UTC) - S3 Data Access Chain Hardening

Scope: close P0 blocker for scale-out by adding explicit S3 reader chain for WebDataset/JSONL/Parquet and fail-fast checks.

### Implemented
- New shared S3 IO helper:
  - `src/cm_omni/data/s3_io.py`
  - reader command resolution priority:
    - `CM_OMNI_S3_READER_CMD`
    - `aws s3 cp {url} -`
    - `s3cmd cat {url}`
- Data loader integration:
  - `src/cm_omni/data/webdataset_loader.py`:
    - brace expansion + `s3://` -> `pipe:` translation
    - strict fail when no S3 reader command
  - `src/cm_omni/data/jsonl_loader.py`:
    - S3 object download via configured reader command
  - `src/cm_omni/data/parquet_loader.py`:
    - S3 object download to temp parquet before pandas read
- Preflight/readiness integration:
  - `src/cm_omni/training/readiness_check.py` now errors in strict mode when S3 paths exist but S3 reader is unavailable
  - `scripts/21_check_industrial_readiness.py` now checks S3 reader availability for stage configs
- New validation scripts:
  - `scripts/24_validate_s3_access.sh`
  - `scripts/25_cluster_stage1_smoke_s3.sh`

### Commands + results
- `pytest -q tests/test_s3_io.py tests/test_data_pipeline.py tests/test_data_manifest.py`
  - PASS (`12 passed`)
- `pytest -q tests`
  - PASS (`60 passed, 15 warnings`)
- `CM_OMNI_S3_READER_CMD='cat {url}' bash scripts/24_validate_s3_access.sh --url 's3://cm-omni/stage1-text/{000000..000001}.tar' --skip-read`
  - PASS (reader chain + URL expansion validated)
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage1_text_pretrain_3b.yaml text_pretrain`
  - FAIL as expected on this host:
    - `S3 data paths detected but no S3 reader command is available. Set CM_OMNI_S3_READER_CMD or install awscli/s3cmd.`

## 2026-04-25 (UTC) - Stop Stage1 Lowmem + Run Stage2/Stage3 with Generated Local Data

Scope: stop ongoing stage1 lowmem run, generate local stage2/stage3 training data, and execute stage2/stage3 lowmem training.

### Actions
- Stopped running stage1 lowmem training process via SIGINT.
- Added synthetic data generator:
  - `scripts/26_generate_stage23_synthetic_data.py`
- Generated local datasets:
  - `cm_omni_minimal_datasets/data/generated/stage2_omni_{train,eval}.jsonl`
  - `cm_omni_minimal_datasets/data/generated/stage3_talker_{train,eval}.jsonl`
- Added lowmem stage configs:
  - `configs/stage2_omni_pretrain_single_gpu_lowmem.yaml`
  - `configs/stage3_talker_single_gpu_lowmem.yaml`

### Readiness
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage2_omni_pretrain_single_gpu_lowmem.yaml omni_pretrain`
  - PASS
- `bash scripts/13_check_linux_gpu_readiness.sh configs/stage3_talker_single_gpu_lowmem.yaml talker`
  - PASS

### Training commands + results
- Stage2:
  - `torchrun ... -m cm_omni.training.train_omni_pretrain --config configs/stage2_omni_pretrain_single_gpu_lowmem.yaml --steps 80 ...`
  - PASS (`[stage2] done`)
  - final step80 metrics:
    - `total_loss=4.8691`
    - `text_loss=0.0008`
    - `speech_loss=6.9547`
- Stage3:
  - `torchrun ... -m cm_omni.training.train_talker --config configs/stage3_talker_single_gpu_lowmem.yaml --steps 80 ...`
  - PASS (`[stage3] done`)
  - final step80 metrics:
    - `total_loss=12.7659`
    - `text_loss=7.2790`
    - `speech_loss=6.9427`

### Artifacts
- Stage2 summary:
  - `checkpoints/stage2/metrics_summary.json`
  - `checkpoints/stage2/metrics_summary.md`
- Stage3 summary:
  - `checkpoints/stage3/metrics_summary.json`
  - `checkpoints/stage3/metrics_summary.md`

## 2026-04-25 (UTC) - Decoupled Offline Data Governance

Scope: strengthen data governance and add an offline governance pipeline decoupled from online training governance.

### Implemented
- Added independent offline governance package:
  - `src/cm_omni/data_governance/offline/__init__.py`
  - `src/cm_omni/data_governance/offline/pipeline.py`
- Added offline governance profile:
  - `configs/governance/offline_stage23_governance.yaml`
- Added execution scripts:
  - `scripts/27_run_offline_data_governance.py`
  - `scripts/27_run_offline_data_governance.sh`
- Added tests:
  - `tests/test_offline_data_governance.py`

### Notes
- Offline governance implementation is intentionally decoupled from online `core.py` path.

## 2026-04-25 (UTC) - One-Click Governed Bundle Prep (Offline)

Scope: add a single command to produce governed train/eval datasets and training manifest together.

### Implemented
- New offline bundle prepare module:
  - `src/cm_omni/data_governance/offline/prepare.py`
  - API: `prepare_governed_dataset_bundle(...)`
- New scripts:
  - `scripts/28_prepare_governed_dataset.py`
  - `scripts/28_prepare_governed_dataset.sh`
- New test:
  - `tests/test_offline_governance_prepare.py`

### Notes
- This path remains decoupled from online training-time governance code.

## 2026-04-25 (UTC) - Stage2/Stage3 Switched to Governed Data + Verification

Scope: switch lowmem stage2/stage3 training configs to offline-governed clean datasets and manifest-backed strict validation, then run short GPU verification.

### Implemented
- Generated governed bundles under repo:
  - `cm_omni_minimal_datasets/data/governed/stage2`
  - `cm_omni_minimal_datasets/data/governed/stage3`
- Generated manifests:
  - `configs/manifests_generated/stage2_omni_governed_manifest.yaml`
  - `configs/manifests_generated/stage3_talker_governed_manifest.yaml`
- Added stage3-specific offline profile:
  - `configs/governance/offline_stage3_talker_governance.yaml`
- Updated lowmem configs:
  - `configs/stage2_omni_pretrain_single_gpu_lowmem.yaml`
  - `configs/stage3_talker_single_gpu_lowmem.yaml`
  - now use governed `train_clean.jsonl` / `eval_clean.jsonl`
  - enable strict manifest check:
    - `runtime.data_manifest_path`
    - `runtime.strict_data_manifest: true`

### Bundle results
- Stage2 governed bundle:
  - `train_output_records=512`
  - `eval_output_records=64`
- Stage3 governed bundle:
  - `train_output_records=512`
  - `eval_output_records=64`

### Verification commands + results
- `torchrun ... -m cm_omni.training.train_omni_pretrain --config configs/stage2_omni_pretrain_single_gpu_lowmem.yaml --steps 10 ...`
  - PASS (`[stage2] done`)
  - step10: `total_loss=5.2529`, `text_loss=0.3920`, `speech_loss=6.9442`
- `MASTER_PORT=29501 torchrun ... -m cm_omni.training.train_talker --config configs/stage3_talker_single_gpu_lowmem.yaml --steps 10 ...`
  - PASS (`[stage3] done`)
  - step10: `total_loss=16.1621`, `text_loss=11.5245`, `speech_loss=6.9424`

### Notes
- Stage3 verification was rerun with `MASTER_PORT=29501` to avoid rendezvous port conflict.
