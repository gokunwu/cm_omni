"""Data manifest validation utilities for 3B pretraining readiness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
        return out
    return []


def _path_exists(path_text: str, data_root: Path) -> bool:
    if path_text.startswith("s3://"):
        return True
    path = Path(path_text)
    if path.is_absolute():
        return path.exists()
    rooted = (data_root / path).resolve()
    if rooted.exists():
        return True
    cwd = (Path.cwd() / path).resolve()
    if cwd.exists():
        return True
    wildcard = any(ch in path_text for ch in ("*", "?", "[", "]", "{", "}"))
    if wildcard:
        if list(Path.cwd().glob(path_text)):
            return True
        if list(data_root.glob(path_text)):
            return True
    return False


def _resolve_local(path_text: str, data_root: Path) -> Path | None:
    path = Path(path_text)
    if path.is_absolute():
        return path if path.exists() else None
    rooted = (data_root / path).resolve()
    if rooted.exists():
        return rooted
    cwd = (Path.cwd() / path).resolve()
    if cwd.exists():
        return cwd
    return None


def _sample_jsonl(path: Path, max_samples: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
            if len(rows) >= max_samples:
                break
    return rows


def _sample_parquet(path: Path, max_samples: int) -> List[Dict[str, Any]]:
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return []
    frame = pd.read_parquet(path).head(max_samples)
    return [dict(row) for row in frame.to_dict(orient="records")]


def _validate_records_required_fields(
    rows: Sequence[Dict[str, Any]],
    required_fields: Sequence[str],
    *,
    path_text: str,
    split: str,
    errors: List[str],
) -> None:
    if not required_fields:
        return
    if not rows:
        errors.append(f"{split}: no sample rows available for required-field check: {path_text}")
        return
    for field in required_fields:
        missing = 0
        for row in rows:
            value = row.get(field)
            if value is None:
                missing += 1
        if missing == len(rows):
            errors.append(f"{split}: required field '{field}' missing in sampled rows: {path_text}")


def _validate_entry(
    entry: Dict[str, Any],
    *,
    split: str,
    data_root: Path,
    max_samples: int,
    strict_dependencies: bool,
    errors: List[str],
    warnings: List[str],
) -> None:
    path_text = str(entry.get("path", "")).strip()
    format_name = str(entry.get("format", "")).strip().lower()
    required_fields = _as_list(entry.get("required_fields"))

    if not path_text:
        errors.append(f"{split}: empty path in manifest entry")
        return
    if not format_name:
        errors.append(f"{split}: missing format for path {path_text}")
        return

    if not _path_exists(path_text, data_root=data_root):
        errors.append(f"{split}: data path not found: {path_text}")
        return

    if path_text.startswith("s3://"):
        return

    local = _resolve_local(path_text, data_root=data_root)
    if local is None:
        errors.append(f"{split}: failed to resolve local path: {path_text}")
        return

    if format_name == "jsonl":
        rows = _sample_jsonl(local, max_samples=max_samples)
        _validate_records_required_fields(rows, required_fields, path_text=path_text, split=split, errors=errors)
        return

    if format_name == "parquet":
        try:
            rows = _sample_parquet(local, max_samples=max_samples)
        except Exception as exc:
            if strict_dependencies:
                errors.append(f"{split}: parquet sampling failed for {path_text}: {exc!r}")
            else:
                warnings.append(f"{split}: parquet sampling failed for {path_text}: {exc!r}")
            return
        if not rows and strict_dependencies:
            errors.append(f"{split}: parquet sampling produced no rows for {path_text}")
            return
        _validate_records_required_fields(rows, required_fields, path_text=path_text, split=split, errors=errors)
        return

    if format_name in {"webdataset", "tar"}:
        # For tar shards we validate only path presence here.
        return

    errors.append(f"{split}: unsupported format '{format_name}' for path {path_text}")


def load_data_manifest(path: str | Path) -> Dict[str, Any]:
    source = Path(path)
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Manifest root must be a mapping: {source}")
    return data


def validate_data_manifest(
    manifest_path: str | Path,
    *,
    data_root: str | Path = "",
    max_samples: int = 16,
    strict_dependencies: bool = False,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    data = load_data_manifest(manifest_path)
    root = Path(data_root).resolve() if str(data_root).strip() else Path.cwd()

    errors: List[str] = []
    warnings: List[str] = []
    stage = str(data.get("stage", "")).strip()
    if not stage:
        errors.append("manifest missing 'stage'")

    train_entries = data.get("train", [])
    eval_entries = data.get("eval", [])
    if not isinstance(train_entries, list) or not train_entries:
        errors.append("manifest 'train' must be a non-empty list")
    if eval_entries is None:
        eval_entries = []
    if not isinstance(eval_entries, list):
        errors.append("manifest 'eval' must be a list")
        eval_entries = []

    for item in train_entries if isinstance(train_entries, list) else []:
        if isinstance(item, dict):
            _validate_entry(
                item,
                split="train",
                data_root=root,
                max_samples=max_samples,
                strict_dependencies=strict_dependencies,
                errors=errors,
                warnings=warnings,
            )
        else:
            errors.append("train: manifest entry must be a mapping")

    for item in eval_entries if isinstance(eval_entries, list) else []:
        if isinstance(item, dict):
            _validate_entry(
                item,
                split="eval",
                data_root=root,
                max_samples=max_samples,
                strict_dependencies=strict_dependencies,
                errors=errors,
                warnings=warnings,
            )
        else:
            errors.append("eval: manifest entry must be a mapping")

    summary = {
        "manifest_path": str(Path(manifest_path).resolve()),
        "stage": stage,
        "train_entries": len(train_entries) if isinstance(train_entries, list) else 0,
        "eval_entries": len(eval_entries) if isinstance(eval_entries, list) else 0,
        "errors": len(errors),
        "warnings": len(warnings),
    }
    return errors, warnings, summary
