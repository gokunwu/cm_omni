#!/usr/bin/env python3
"""Validate industrial training readiness across 1-10 control items."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from cm_omni.data_governance import validate_data_governance_profile
from cm_omni.data.s3_io import has_s3_reader_command
from cm_omni.industrial.compliance import check_path_permissions, validate_data_license_manifest
from cm_omni.industrial.eval_gate import load_eval_gate
from cm_omni.training.data_pipeline import resolve_stage_data_paths
from cm_omni.training.stage_config import load_stage_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Industrial readiness checker")
    parser.add_argument("--state-dir", default="ops/state")
    parser.add_argument(
        "--stage-configs",
        nargs="*",
        default=[
            "configs/stage1_text_pretrain_3b.yaml",
            "configs/stage2_omni_pretrain_3b.yaml",
            "configs/stage3_talker_3b.yaml",
        ],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    errors: List[str] = []
    warnings: List[str] = []

    # 1/2 data lifecycle + governance
    for config_path in args.stage_configs:
        cfg = load_stage_config(config_path)
        gov_path = cfg.runtime.data_governance_profile_path.strip()
        if not gov_path:
            errors.append(f"{config_path}: runtime.data_governance_profile_path is empty")
            continue
        gov_errors, gov_warnings, _ = validate_data_governance_profile(gov_path, data_root=cfg.runtime.data_root)
        errors.extend([f"{config_path}: {msg}" for msg in gov_errors])
        warnings.extend([f"{config_path}: {msg}" for msg in gov_warnings])
        train_paths = resolve_stage_data_paths(cfg, stage_name=cfg.stage_name, split="train")
        eval_paths = resolve_stage_data_paths(cfg, stage_name=cfg.stage_name, split="eval")
        merged = [*train_paths, *eval_paths]
        has_s3 = any(str(item).startswith("s3://") for item in merged)
        if has_s3 and not has_s3_reader_command():
            errors.append(
                f"{config_path}: S3 paths detected but no S3 reader command is available "
                "(set CM_OMNI_S3_READER_CMD or install awscli/s3cmd)"
            )

    # 7 eval gate configs
    gate_paths = [
        Path("configs/industrial/eval_gate_stage1.yaml"),
        Path("configs/industrial/eval_gate_stage2.yaml"),
        Path("configs/industrial/eval_gate_stage3.yaml"),
    ]
    for gate in gate_paths:
        if not gate.exists():
            errors.append(f"missing eval gate config: {gate}")
            continue
        try:
            load_eval_gate(gate)
        except Exception as exc:
            errors.append(f"eval gate invalid {gate}: {exc!r}")

    # 8 compliance baseline
    license_errors, _ = validate_data_license_manifest("configs/industrial/data_license_manifest.yaml")
    errors.extend([f"license_manifest: {item}" for item in license_errors])

    # 9/10 state files
    state_dir = Path(args.state_dir)
    for name in ("data_lifecycle.json", "job_queue.json", "release_registry.json"):
        path = state_dir / name
        if not path.exists():
            warnings.append(f"state file missing (run scripts/20_bootstrap_industrial_control_plane.sh): {path}")
        else:
            errors.extend([f"permissions: {item}" for item in check_path_permissions(path)])

    if errors:
        print("[industrial-readiness] FAIL")
        for idx, item in enumerate(errors, 1):
            print(f"[industrial-readiness][error {idx}] {item}")
        for idx, item in enumerate(warnings, 1):
            print(f"[industrial-readiness][warn {idx}] {item}")
        raise SystemExit(1)

    print("[industrial-readiness] PASS")
    for idx, item in enumerate(warnings, 1):
        print(f"[industrial-readiness][warn {idx}] {item}")


if __name__ == "__main__":
    main()
