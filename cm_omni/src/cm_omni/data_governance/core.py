"""Dataset governance utilities for production training pipelines."""

from __future__ import annotations

import json
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import yaml

from cm_omni.data_governance.advanced import detect_pii_spans, drop_semantic_duplicates, toxicity_score


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def _as_str_list(value: Any) -> List[str]:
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


def _text_from_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    texts: List[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            texts.append(content.strip())
            continue
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "text":
                continue
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return " ".join(texts)


def _record_text(record: Mapping[str, Any]) -> str:
    for key in ("text", "prompt"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    text = _text_from_messages(record.get("messages"))
    if text:
        return text
    return ""


def _has_meaningful_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True


def _resolve_path(raw_path: str, data_root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    rooted = (data_root / path).resolve()
    if rooted.exists():
        return rooted
    return (Path.cwd() / path).resolve()


def _stable_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except Exception:
        return repr(value)


@dataclass
class DataGovernanceProfile:
    required_any_fields: List[str]
    min_text_chars: int
    max_text_chars: int
    min_quality_score: float | None
    dedup_enabled: bool
    dedup_fields: List[str]
    semantic_dedup_enabled: bool
    semantic_dedup_threshold: float
    semantic_dedup_ngram: int
    shuffle_before_cap: bool
    max_records: int
    random_seed: int
    block_pii: bool
    max_toxicity_score: float | None

    @classmethod
    def defaults(cls) -> "DataGovernanceProfile":
        return cls(
            required_any_fields=[],
            min_text_chars=0,
            max_text_chars=0,
            min_quality_score=None,
            dedup_enabled=False,
            dedup_fields=["text", "prompt", "messages"],
            semantic_dedup_enabled=False,
            semantic_dedup_threshold=0.98,
            semantic_dedup_ngram=3,
            shuffle_before_cap=True,
            max_records=0,
            random_seed=42,
            block_pii=False,
            max_toxicity_score=None,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "DataGovernanceProfile":
        filters = raw.get("filters", {})
        dedup = raw.get("dedup", {})
        sampling = raw.get("sampling", {})
        safety = raw.get("safety", {})
        if not isinstance(filters, Mapping):
            filters = {}
        if not isinstance(dedup, Mapping):
            dedup = {}
        if not isinstance(sampling, Mapping):
            sampling = {}
        if not isinstance(safety, Mapping):
            safety = {}

        min_quality_raw = filters.get("min_quality_score")
        min_quality_score: float | None
        if min_quality_raw is None or str(min_quality_raw).strip() == "":
            min_quality_score = None
        else:
            min_quality_score = _as_float(min_quality_raw, float("nan"))
            if min_quality_score != min_quality_score:
                raise ValueError("filters.min_quality_score must be a float")

        max_toxicity_raw = safety.get("max_toxicity_score")
        max_toxicity_score: float | None
        if max_toxicity_raw is None or str(max_toxicity_raw).strip() == "":
            max_toxicity_score = None
        else:
            max_toxicity_score = _as_float(max_toxicity_raw, float("nan"))
            if max_toxicity_score != max_toxicity_score:
                raise ValueError("safety.max_toxicity_score must be a float")

        min_text_chars = _as_int(filters.get("min_text_chars"), 0)
        max_text_chars = _as_int(filters.get("max_text_chars"), 0)
        max_records = _as_int(sampling.get("max_records"), 0)
        semantic_threshold = _as_float(dedup.get("semantic_similarity_threshold"), 0.98)
        semantic_ngram = _as_int(dedup.get("semantic_ngram_size"), 3)

        if min_text_chars < 0:
            raise ValueError("filters.min_text_chars must be >= 0")
        if max_text_chars < 0:
            raise ValueError("filters.max_text_chars must be >= 0")
        if max_text_chars > 0 and max_text_chars < min_text_chars:
            raise ValueError("filters.max_text_chars must be >= filters.min_text_chars")
        if max_records < 0:
            raise ValueError("sampling.max_records must be >= 0")
        if semantic_threshold < 0.0 or semantic_threshold > 1.0:
            raise ValueError("dedup.semantic_similarity_threshold must be in [0, 1]")
        if semantic_ngram < 1:
            raise ValueError("dedup.semantic_ngram_size must be >= 1")

        required_any_fields = _as_str_list(filters.get("required_any_fields"))
        dedup_fields = _as_str_list(dedup.get("fields"))
        if not dedup_fields:
            dedup_fields = ["text", "prompt", "messages"]

        return cls(
            required_any_fields=required_any_fields,
            min_text_chars=min_text_chars,
            max_text_chars=max_text_chars,
            min_quality_score=min_quality_score,
            dedup_enabled=_as_bool(dedup.get("enabled"), False),
            dedup_fields=dedup_fields,
            semantic_dedup_enabled=_as_bool(dedup.get("semantic_enabled"), False),
            semantic_dedup_threshold=semantic_threshold,
            semantic_dedup_ngram=semantic_ngram,
            shuffle_before_cap=_as_bool(sampling.get("shuffle"), True),
            max_records=max_records,
            random_seed=_as_int(sampling.get("seed"), 42),
            block_pii=_as_bool(safety.get("block_pii"), False),
            max_toxicity_score=max_toxicity_score,
        )


def load_data_governance_profile(path: str | Path) -> Dict[str, Any]:
    source = Path(path)
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Governance profile root must be a mapping: {source}")
    return data


def validate_data_governance_profile(
    profile_path: str | Path,
    *,
    data_root: str | Path = "",
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    root = Path(data_root).resolve() if str(data_root).strip() else Path.cwd()
    source = _resolve_path(str(profile_path), data_root=root)
    errors: List[str] = []
    warnings_list: List[str] = []

    if not source.exists():
        errors.append(f"profile not found: {profile_path}")
        return errors, warnings_list, {"profile_path": str(source), "errors": len(errors), "warnings": 0}

    try:
        raw = load_data_governance_profile(source)
        profile = DataGovernanceProfile.from_mapping(raw)
    except Exception as exc:
        errors.append(f"profile parse failed: {exc!r}")
        return errors, warnings_list, {"profile_path": str(source), "errors": len(errors), "warnings": 0}

    unknown_sections = sorted(set(raw.keys()) - {"version", "name", "filters", "dedup", "sampling", "safety"})
    if unknown_sections:
        warnings_list.append(f"unknown top-level sections: {', '.join(unknown_sections)}")

    summary = {
        "profile_path": str(source),
        "required_any_fields": len(profile.required_any_fields),
        "dedup_enabled": bool(profile.dedup_enabled),
        "semantic_dedup_enabled": bool(profile.semantic_dedup_enabled),
        "max_records": int(profile.max_records),
        "errors": len(errors),
        "warnings": len(warnings_list),
    }
    return errors, warnings_list, summary


def _record_dedup_key(record: Mapping[str, Any], dedup_fields: Sequence[str]) -> str:
    values: List[str] = []
    for key in dedup_fields:
        values.append(f"{key}={_stable_json(record.get(key))}")
    if not values:
        return _stable_json(record)
    return "|".join(values)


def apply_data_governance(
    records: Sequence[Dict[str, Any]],
    *,
    stage_name: str,
    split: str,
    profile_path: str = "",
    strict: bool = False,
    data_root: str | Path = "",
    report_dir: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = Path(data_root).resolve() if str(data_root).strip() else Path.cwd()
    profile_source = profile_path.strip()
    profile = DataGovernanceProfile.defaults()
    profile_error: str | None = None

    if profile_source:
        source = _resolve_path(profile_source, data_root=root)
        try:
            raw = load_data_governance_profile(source)
            profile = DataGovernanceProfile.from_mapping(raw)
            profile_source = str(source)
        except Exception as exc:
            profile_error = f"profile load failed: {exc!r}"
            if strict:
                raise RuntimeError(profile_error) from exc
    elif strict:
        raise RuntimeError("strict data governance requires runtime.data_governance_profile_path")

    dropped_missing_fields = 0
    dropped_text_len = 0
    dropped_quality = 0
    dropped_pii = 0
    dropped_toxic = 0
    retained: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {}

    for record in records:
        text = _record_text(record)
        if profile.required_any_fields:
            if not any(_has_meaningful_value(record.get(field)) for field in profile.required_any_fields):
                dropped_missing_fields += 1
                continue
        if profile.min_text_chars > 0 and len(text) < profile.min_text_chars:
            dropped_text_len += 1
            continue
        if profile.max_text_chars > 0 and len(text) > profile.max_text_chars:
            dropped_text_len += 1
            continue
        if profile.min_quality_score is not None:
            raw_quality = record.get("quality_score")
            quality = _as_float(raw_quality, float("-inf"))
            if quality < profile.min_quality_score:
                dropped_quality += 1
                continue
        if profile.block_pii and text:
            if detect_pii_spans(text):
                dropped_pii += 1
                continue
        if profile.max_toxicity_score is not None and text:
            if toxicity_score(text) > profile.max_toxicity_score:
                dropped_toxic += 1
                continue

        source_name = str(record.get("source", "unknown")).strip() or "unknown"
        source_counts[source_name] = source_counts.get(source_name, 0) + 1
        retained.append(record)

    dedup_removed = 0
    semantic_removed = 0
    if profile.dedup_enabled and retained:
        deduped: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for record in retained:
            key = _record_dedup_key(record, profile.dedup_fields)
            if key in seen:
                dedup_removed += 1
                continue
            seen.add(key)
            deduped.append(record)
        retained = deduped

    if profile.semantic_dedup_enabled and retained:
        retained, semantic_removed = drop_semantic_duplicates(
            retained,
            text_getter=lambda row: _record_text(row),
            similarity_threshold=profile.semantic_dedup_threshold,
            ngram_size=profile.semantic_dedup_ngram,
        )

    capped_removed = 0
    if profile.max_records > 0 and len(retained) > profile.max_records:
        capped_removed = len(retained) - profile.max_records
        if profile.shuffle_before_cap:
            rng = random.Random(profile.random_seed)
            shuffled = list(retained)
            rng.shuffle(shuffled)
            retained = shuffled[: profile.max_records]
        else:
            retained = retained[: profile.max_records]

    report: Dict[str, Any] = {
        "stage": stage_name,
        "split": split,
        "profile_path": profile_source,
        "strict": bool(strict),
        "input_records": len(records),
        "output_records": len(retained),
        "dropped_missing_fields": dropped_missing_fields,
        "dropped_text_length": dropped_text_len,
        "dropped_quality": dropped_quality,
        "dropped_pii": dropped_pii,
        "dropped_toxicity": dropped_toxic,
        "dropped_dedup": dedup_removed,
        "dropped_semantic_dedup": semantic_removed,
        "dropped_max_records": capped_removed,
        "source_counts": source_counts,
    }
    if profile_error is not None:
        report["warning"] = profile_error
        warnings.warn(
            f"Data governance profile load failed for stage='{stage_name}' split='{split}', fallback to defaults: {profile_error}",
            stacklevel=2,
        )

    if report_dir.strip():
        output_dir = _resolve_path(report_dir.strip(), data_root=root)
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"data_governance_{stage_name}_{split}.json"
            output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            report["report_path"] = str(output_path)
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Failed to write governance report: {exc!r}") from exc
            warnings.warn(f"Failed to write governance report: {exc!r}", stacklevel=2)
            report["warning"] = f"report write failed: {exc!r}"

    return retained, report

