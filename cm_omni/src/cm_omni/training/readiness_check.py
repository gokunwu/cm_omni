"""Preflight checks for Linux GPU stage training."""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
from pathlib import Path
from typing import List, Sequence

import torch

from cm_omni.data.s3_io import has_s3_reader_command
from cm_omni.data_governance import validate_data_governance_profile
from cm_omni.training.data_manifest import validate_data_manifest
from cm_omni.training.data_pipeline import resolve_stage_data_paths
from cm_omni.training.stage_config import load_stage_config


def _path_pattern_exists(raw: str, data_root: Path) -> bool:
    text = raw.strip()
    if not text:
        return False
    if text.startswith("s3://"):
        return True

    candidate = Path(text)
    if candidate.is_absolute() and candidate.exists():
        return True
    rooted = (data_root / candidate).resolve()
    if rooted.exists():
        return True
    cwd_candidate = (Path.cwd() / candidate).resolve()
    if cwd_candidate.exists():
        return True
    wildcard = any(ch in text for ch in ("*", "?", "[", "]", "{", "}"))
    if wildcard:
        if list(Path.cwd().glob(text)):
            return True
        if list(data_root.glob(text)):
            return True
    return False


def _maybe_import(dep_name: str) -> bool:
    try:
        importlib.import_module(dep_name)
        return True
    except Exception:
        return False


def _validate_paths(paths: Sequence[str], *, data_root: Path, split: str, errors: List[str]) -> None:
    if not paths:
        errors.append(f"{split} data paths are empty")
        return
    for path in paths:
        if not _path_pattern_exists(path, data_root=data_root):
            errors.append(f"{split} data path not found or unmatched pattern: {path}")


def run_checks(config_path: str, default_stage: str | None = None) -> int:
    errors: List[str] = []
    warnings: List[str] = []

    cfg = load_stage_config(config_path, default_stage=default_stage)
    data_root = Path(cfg.runtime.data_root).resolve() if cfg.runtime.data_root else Path.cwd()
    strict_mode = bool(cfg.runtime.production_mode or cfg.runtime.strict_dependencies or cfg.runtime.strict_tokenizer)
    strict_media_frontend = bool(cfg.runtime.strict_media_frontend or cfg.runtime.production_mode)
    strict_speech_codec = bool(cfg.runtime.strict_speech_codec or cfg.runtime.production_mode)
    strict_data_manifest = bool(cfg.runtime.strict_data_manifest or cfg.runtime.production_mode)
    strict_data_governance = bool(cfg.runtime.strict_data_governance)
    enable_data_governance = bool(cfg.runtime.enable_data_governance or strict_data_governance)

    if platform.system() != "Linux":
        errors.append("host OS is not Linux")
    if not torch.cuda.is_available():
        errors.append("torch.cuda.is_available() is False")
    if shutil.which("torchrun") is None:
        errors.append("torchrun not found in PATH")
    if cfg.parallel.deepspeed_zero3 and not _maybe_import("deepspeed"):
        errors.append("parallel.deepspeed_zero3=true but deepspeed is not importable")
    if cfg.parallel.fsdp and cfg.parallel.deepspeed_zero3:
        errors.append("parallel.fsdp and parallel.deepspeed_zero3 cannot both be true")

    train_paths = resolve_stage_data_paths(cfg, stage_name=cfg.stage_name, split="train")
    _validate_paths(train_paths, data_root=data_root, split="train", errors=errors)

    eval_every = int(cfg.schedule.eval_every)
    if eval_every > 0:
        eval_paths = resolve_stage_data_paths(cfg, stage_name=cfg.stage_name, split="eval")
        _validate_paths(eval_paths, data_root=data_root, split="eval", errors=errors)

    tokenizer_path = cfg.runtime.tokenizer_path.strip()
    if cfg.runtime.strict_tokenizer or cfg.runtime.production_mode:
        if not tokenizer_path:
            errors.append("strict tokenizer mode enabled but runtime.tokenizer_path is empty")
        else:
            token_path = Path(tokenizer_path)
            if not token_path.exists():
                errors.append(f"tokenizer_path does not exist: {tokenizer_path}")
            elif token_path.is_file():
                errors.append(
                    "strict tokenizer mode requires a local HF tokenizer directory, not a simple tokenizer file"
                )
            elif not (token_path / "tokenizer.json").exists():
                errors.append(f"tokenizer_path directory missing tokenizer.json: {tokenizer_path}")
    elif tokenizer_path and not Path(tokenizer_path).exists():
        warnings.append(f"tokenizer_path does not exist: {tokenizer_path}")

    speech_codec_backend = cfg.runtime.speech_codec_backend.strip().lower()
    speech_codec_path = cfg.runtime.speech_codec_path.strip()
    need_codec = cfg.stage_name in {"omni_pretrain", "talker"}
    if need_codec and strict_speech_codec:
        if not speech_codec_backend:
            errors.append("strict speech codec mode enabled but runtime.speech_codec_backend is empty")
        if speech_codec_backend == "hf_encodec" and not speech_codec_path:
            errors.append("hf_encodec backend requires non-empty runtime.speech_codec_path")
        if speech_codec_backend == "hf_encodec" and speech_codec_path and not Path(speech_codec_path).exists():
            errors.append(f"speech_codec_path does not exist: {speech_codec_path}")

    merged_paths = list(train_paths)
    if eval_every > 0:
        merged_paths.extend(resolve_stage_data_paths(cfg, stage_name=cfg.stage_name, split="eval"))
    has_parquet = any(path.endswith(".parquet") for path in merged_paths)
    has_shards = any(path.endswith(".tar") or path.startswith("s3://") for path in merged_paths)
    has_s3 = any(path.startswith("s3://") for path in merged_paths)

    if has_s3 and not has_s3_reader_command():
        message = (
            "S3 data paths detected but no S3 reader command is available. "
            "Set CM_OMNI_S3_READER_CMD or install awscli/s3cmd."
        )
        if strict_mode:
            errors.append(message)
        else:
            warnings.append(message)

    if has_parquet:
        for dep in ("pandas", "pyarrow"):
            if not _maybe_import(dep):
                message = f"missing dependency for parquet input: {dep}"
                if strict_mode:
                    errors.append(message)
                else:
                    warnings.append(message)
    if has_shards and not _maybe_import("webdataset"):
        message = "missing dependency for shard input: webdataset"
        if strict_mode:
            errors.append(message)
        else:
            warnings.append(message)
    if cfg.runtime.enable_raw_media_frontend or strict_media_frontend:
        for dep in ("PIL", "torchaudio", "decord"):
            if not _maybe_import(dep):
                message = f"missing dependency for raw media frontend: {dep}"
                if strict_media_frontend:
                    errors.append(message)
                else:
                    warnings.append(message)
    if need_codec and speech_codec_backend == "hf_encodec" and not _maybe_import("transformers"):
        message = "missing dependency for hf_encodec backend: transformers"
        if strict_speech_codec:
            errors.append(message)
        else:
            warnings.append(message)

    manifest_path = cfg.runtime.data_manifest_path.strip()
    if strict_data_manifest and not manifest_path:
        errors.append("strict data manifest mode enabled but runtime.data_manifest_path is empty")
    if manifest_path:
        try:
            man_errors, man_warnings, _ = validate_data_manifest(
                manifest_path=manifest_path,
                data_root=cfg.runtime.data_root,
                max_samples=16,
                strict_dependencies=bool(cfg.runtime.strict_dependencies or cfg.runtime.production_mode),
            )
            errors.extend([f"manifest: {item}" for item in man_errors])
            warnings.extend([f"manifest: {item}" for item in man_warnings])
        except Exception as exc:
            errors.append(f"manifest validation failed: {exc!r}")

    governance_profile_path = cfg.runtime.data_governance_profile_path.strip()
    if strict_data_governance and not governance_profile_path:
        errors.append("strict data governance enabled but runtime.data_governance_profile_path is empty")
    if enable_data_governance and governance_profile_path:
        try:
            gov_errors, gov_warnings, _ = validate_data_governance_profile(
                governance_profile_path,
                data_root=cfg.runtime.data_root,
            )
            errors.extend([f"data_governance: {item}" for item in gov_errors])
            warnings.extend([f"data_governance: {item}" for item in gov_warnings])
        except Exception as exc:
            errors.append(f"data_governance validation failed: {exc!r}")

    if errors:
        print("[readiness] FAIL")
        for idx, item in enumerate(errors, 1):
            print(f"[readiness][error {idx}] {item}")
        for idx, item in enumerate(warnings, 1):
            print(f"[readiness][warn {idx}] {item}")
        return 1

    print("[readiness] PASS")
    print(f"[readiness] stage={cfg.stage_name} config={Path(config_path).resolve()}")
    for idx, item in enumerate(warnings, 1):
        print(f"[readiness][warn {idx}] {item}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CM-Omni Linux GPU preflight checks")
    parser.add_argument("--config", required=True, help="stage config path (or model config with --default-stage)")
    parser.add_argument("--default-stage", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise SystemExit(run_checks(config_path=args.config, default_stage=args.default_stage))


if __name__ == "__main__":
    main()
