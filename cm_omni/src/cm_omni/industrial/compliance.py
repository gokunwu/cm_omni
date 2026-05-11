"""Security/compliance checks for training pipelines."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml


def validate_required_env_vars(names: Sequence[str]) -> List[str]:
    missing: List[str] = []
    for key in names:
        text = str(key).strip()
        if not text:
            continue
        if not os.environ.get(text):
            missing.append(text)
    return missing


def validate_data_license_manifest(path: str | Path) -> Tuple[List[str], Dict[str, Any]]:
    source = Path(path)
    errors: List[str] = []
    if not source.exists():
        return [f"license manifest not found: {source}"], {}
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
    else:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return ["license manifest root must be mapping"], {}
    datasets = payload.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        errors.append("datasets must be a non-empty list")
        return errors, payload
    for idx, item in enumerate(datasets):
        if not isinstance(item, dict):
            errors.append(f"datasets[{idx}] must be mapping")
            continue
        for field in ("name", "license", "source", "owner"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"datasets[{idx}] missing '{field}'")
    return errors, payload


def check_path_permissions(path: str | Path, *, reject_world_writable: bool = True) -> List[str]:
    source = Path(path)
    if not source.exists():
        return [f"path not found: {source}"]
    mode = source.stat().st_mode
    errors: List[str] = []
    if reject_world_writable and bool(mode & stat.S_IWOTH):
        errors.append(f"path is world-writable: {source}")
    return errors

