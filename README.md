# cm_omni

[![CI](https://github.com/gokunwu/cm_omni/actions/workflows/ci-minimal.yml/badge.svg)](https://github.com/gokunwu/cm_omni/actions/workflows/ci-minimal.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)

Industrial from-scratch multimodal omni model training codebase (Thinker-Talker, 3-stage pipeline).

## Why This Repo

- Native multimodal training stack from random init (not finetune-only).
- End-to-end 3-stage pipeline (text pretrain -> omni pretrain -> talker).
- Practical industrial hooks (data governance, eval gates, manifests, readiness checks).

## Getting Started

```bash
cd cm_omni
bash scripts/30_download_and_convert_open_data.sh data/open_omni_converted
bash scripts/31_apply_converted_data_to_stage_configs.sh data/open_omni_converted
bash scripts/32_start_stage_train.sh stage1
```

Then run `stage2` and `stage3` after stage1 short-run validation passes.

## Quick Links

- Main docs: [`cm_omni/docs/README.md`](./cm_omni/docs/README.md)
- Training runbook: [`cm_omni/docs/CODEX_RUNBOOK.md`](./cm_omni/docs/CODEX_RUNBOOK.md)
- Contributing guide: [`CONTRIBUTING.md`](./CONTRIBUTING.md)
- Public roadmap: [`ROADMAP.md`](./ROADMAP.md)

## Repository Layout

- `cm_omni/`: primary project code, configs, scripts, tests and docs
- `.github/workflows/`: CI workflows

## Community

- Use Issues for bug reports and feature requests.
- New contributors can start with issues labeled `good first issue`.
