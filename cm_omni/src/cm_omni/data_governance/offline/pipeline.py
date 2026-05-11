"""Offline governance pipeline for dataset preprocessing and curation.

This module is intentionally decoupled from online training-time governance.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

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


def _record_text(record: Mapping[str, Any], text_fields: Sequence[str]) -> str:
    for field in text_fields:
        if field == "messages":
            text = _text_from_messages(record.get("messages"))
            if text:
                return text
            continue
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _char_diversity_ratio(text: str) -> float:
    if not text:
        return 0.0
    normalized = "".join(ch for ch in text if not ch.isspace())
    if not normalized:
        return 0.0
    return float(len(set(normalized))) / float(len(normalized))


def _stable_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except Exception:
        return repr(value)


def _redact_text_by_spans(text: str, spans: Sequence[Tuple[int, int, str]]) -> str:
    if not spans:
        return text
    merged: List[Tuple[int, int]] = []
    for start, end, _ in spans:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end))
    out: List[str] = []
    cursor = 0
    for start, end in merged:
        out.append(text[cursor:start])
        out.append("[PII]")
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _redact_record_text_fields(record: Mapping[str, Any], text_fields: Sequence[str]) -> Dict[str, Any]:
    mutated = copy.deepcopy(dict(record))
    for field in text_fields:
        if field == "messages":
            messages = mutated.get("messages")
            if not isinstance(messages, list):
                continue
            for message in messages:
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, str):
                    spans = detect_pii_spans(content)
                    if spans:
                        message["content"] = _redact_text_by_spans(content, spans)
                    continue
                if not isinstance(content, list):
                    continue
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") != "text":
                        continue
                    text = item.get("text")
                    if isinstance(text, str):
                        spans = detect_pii_spans(text)
                        if spans:
                            item["text"] = _redact_text_by_spans(text, spans)
            continue
        value = mutated.get(field)
        if isinstance(value, str):
            spans = detect_pii_spans(value)
            if spans:
                mutated[field] = _redact_text_by_spans(value, spans)
    return mutated


def _iter_jsonl(paths: Sequence[str | Path]) -> Iterable[Tuple[Dict[str, Any], str]]:
    for raw_path in paths:
        source_path = Path(raw_path)
        with source_path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    value = json.loads(text)
                except json.JSONDecodeError:
                    yield {"__invalid_json__": text}, f"{source_path}:{lineno}"
                    continue
                if isinstance(value, dict):
                    yield value, f"{source_path}:{lineno}"
                else:
                    yield {"__invalid_json__": text}, f"{source_path}:{lineno}"


@dataclass
class OfflineGovernanceProfile:
    required_fields: List[str]
    text_fields: List[str]
    allowed_sources: List[str]
    blocked_sources: List[str]
    min_text_chars: int
    max_text_chars: int
    min_unique_char_ratio: float
    min_quality_score: float | None
    block_pii: bool
    redact_pii: bool
    max_toxicity_score: float | None
    exact_dedup_enabled: bool
    exact_dedup_fields: List[str]
    semantic_dedup_enabled: bool
    semantic_dedup_threshold: float
    semantic_dedup_ngram: int
    max_records: int
    max_records_per_source: int
    shuffle_before_cap: bool
    random_seed: int
    keep_fields: List[str]
    normalize_whitespace: bool
    max_record_bytes: int

    @classmethod
    def defaults(cls) -> "OfflineGovernanceProfile":
        return cls(
            required_fields=[],
            text_fields=["text", "prompt", "messages"],
            allowed_sources=[],
            blocked_sources=[],
            min_text_chars=0,
            max_text_chars=0,
            min_unique_char_ratio=0.0,
            min_quality_score=None,
            block_pii=False,
            redact_pii=False,
            max_toxicity_score=None,
            exact_dedup_enabled=True,
            exact_dedup_fields=["text", "prompt", "messages"],
            semantic_dedup_enabled=False,
            semantic_dedup_threshold=0.98,
            semantic_dedup_ngram=3,
            max_records=0,
            max_records_per_source=0,
            shuffle_before_cap=True,
            random_seed=42,
            keep_fields=[],
            normalize_whitespace=True,
            max_record_bytes=0,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "OfflineGovernanceProfile":
        offline = raw.get("offline", {})
        if not isinstance(offline, Mapping):
            offline = {}
        schema = offline.get("schema", {})
        filters = offline.get("filters", {})
        safety = offline.get("safety", {})
        dedup = offline.get("dedup", {})
        sampling = offline.get("sampling", {})
        output = offline.get("output", {})
        if not isinstance(schema, Mapping):
            schema = {}
        if not isinstance(filters, Mapping):
            filters = {}
        if not isinstance(safety, Mapping):
            safety = {}
        if not isinstance(dedup, Mapping):
            dedup = {}
        if not isinstance(sampling, Mapping):
            sampling = {}
        if not isinstance(output, Mapping):
            output = {}

        min_quality_raw = filters.get("min_quality_score")
        min_quality_score: float | None = None
        if min_quality_raw is not None and str(min_quality_raw).strip() != "":
            min_quality_score = _as_float(min_quality_raw, float("nan"))
            if min_quality_score != min_quality_score:
                raise ValueError("offline.filters.min_quality_score must be float")

        max_toxicity_raw = safety.get("max_toxicity_score")
        max_toxicity_score: float | None = None
        if max_toxicity_raw is not None and str(max_toxicity_raw).strip() != "":
            max_toxicity_score = _as_float(max_toxicity_raw, float("nan"))
            if max_toxicity_score != max_toxicity_score:
                raise ValueError("offline.safety.max_toxicity_score must be float")

        min_unique_char_ratio = _as_float(filters.get("min_unique_char_ratio"), 0.0)
        semantic_threshold = _as_float(dedup.get("semantic_similarity_threshold"), 0.98)
        semantic_ngram = _as_int(dedup.get("semantic_ngram_size"), 3)
        if min_unique_char_ratio < 0.0 or min_unique_char_ratio > 1.0:
            raise ValueError("offline.filters.min_unique_char_ratio must be in [0, 1]")
        if semantic_threshold < 0.0 or semantic_threshold > 1.0:
            raise ValueError("offline.dedup.semantic_similarity_threshold must be in [0, 1]")
        if semantic_ngram < 1:
            raise ValueError("offline.dedup.semantic_ngram_size must be >= 1")

        return cls(
            required_fields=_as_str_list(schema.get("required_fields")),
            text_fields=_as_str_list(schema.get("text_fields")) or ["text", "prompt", "messages"],
            allowed_sources=_as_str_list(filters.get("allowed_sources")),
            blocked_sources=_as_str_list(filters.get("blocked_sources")),
            min_text_chars=max(0, _as_int(filters.get("min_text_chars"), 0)),
            max_text_chars=max(0, _as_int(filters.get("max_text_chars"), 0)),
            min_unique_char_ratio=min_unique_char_ratio,
            min_quality_score=min_quality_score,
            block_pii=_as_bool(safety.get("block_pii"), False),
            redact_pii=_as_bool(safety.get("redact_pii"), False),
            max_toxicity_score=max_toxicity_score,
            exact_dedup_enabled=_as_bool(dedup.get("exact_enabled"), True),
            exact_dedup_fields=_as_str_list(dedup.get("exact_fields")) or ["text", "prompt", "messages"],
            semantic_dedup_enabled=_as_bool(dedup.get("semantic_enabled"), False),
            semantic_dedup_threshold=semantic_threshold,
            semantic_dedup_ngram=semantic_ngram,
            max_records=max(0, _as_int(sampling.get("max_records"), 0)),
            max_records_per_source=max(0, _as_int(sampling.get("max_records_per_source"), 0)),
            shuffle_before_cap=_as_bool(sampling.get("shuffle"), True),
            random_seed=_as_int(sampling.get("seed"), 42),
            keep_fields=_as_str_list(output.get("keep_fields")),
            normalize_whitespace=_as_bool(output.get("normalize_whitespace"), True),
            max_record_bytes=max(0, _as_int(output.get("max_record_bytes"), 0)),
        )


def load_offline_governance_profile(path: str | Path) -> Dict[str, Any]:
    source = Path(path)
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Offline governance profile root must be mapping: {source}")
    return payload


def _normalize_text_fields(record: Dict[str, Any], text_fields: Sequence[str]) -> Dict[str, Any]:
    out = copy.deepcopy(record)
    for field in text_fields:
        if field == "messages":
            messages = out.get("messages")
            if not isinstance(messages, list):
                continue
            for message in messages:
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, str):
                    message["content"] = " ".join(content.split())
                    continue
                if not isinstance(content, list):
                    continue
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text = item.get("text")
                        if isinstance(text, str):
                            item["text"] = " ".join(text.split())
            continue
        value = out.get(field)
        if isinstance(value, str):
            out[field] = " ".join(value.split())
    return out


def _exact_dedup_key(record: Mapping[str, Any], fields: Sequence[str]) -> str:
    if not fields:
        return _stable_json(record)
    parts: List[str] = []
    for field in fields:
        parts.append(f"{field}={_stable_json(record.get(field))}")
    return "|".join(parts)


def _record_has_required_fields(record: Mapping[str, Any], required_fields: Sequence[str]) -> bool:
    for field in required_fields:
        value = record.get(field)
        if value is None:
            return False
        if isinstance(value, str) and not value.strip():
            return False
    return True


def run_offline_data_governance(
    *,
    input_paths: Sequence[str | Path],
    output_path: str | Path,
    profile_path: str | Path,
    rejected_output_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> Dict[str, Any]:
    raw_profile = load_offline_governance_profile(profile_path)
    profile = OfflineGovernanceProfile.from_mapping(raw_profile)

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    reasons: Dict[str, int] = {}

    def _reject(row: Dict[str, Any], reason: str, source_ref: str) -> None:
        reasons[reason] = reasons.get(reason, 0) + 1
        rejected.append({"reason": reason, "source_ref": source_ref, "record": row})

    for row, source_ref in _iter_jsonl(input_paths):
        if "__invalid_json__" in row:
            _reject(row, "invalid_json", source_ref)
            continue
        record: Dict[str, Any] = dict(row)
        if profile.normalize_whitespace:
            record = _normalize_text_fields(record, profile.text_fields)

        if profile.required_fields and not _record_has_required_fields(record, profile.required_fields):
            _reject(record, "missing_required_fields", source_ref)
            continue

        source_name = str(record.get("source", "unknown")).strip() or "unknown"
        if profile.allowed_sources and source_name not in set(profile.allowed_sources):
            _reject(record, "source_not_allowed", source_ref)
            continue
        if profile.blocked_sources and source_name in set(profile.blocked_sources):
            _reject(record, "source_blocked", source_ref)
            continue

        text = _record_text(record, profile.text_fields)
        if profile.min_text_chars > 0 and len(text) < profile.min_text_chars:
            _reject(record, "text_too_short", source_ref)
            continue
        if profile.max_text_chars > 0 and len(text) > profile.max_text_chars:
            _reject(record, "text_too_long", source_ref)
            continue
        if profile.min_unique_char_ratio > 0.0 and text:
            if _char_diversity_ratio(text) < profile.min_unique_char_ratio:
                _reject(record, "text_low_diversity", source_ref)
                continue
        if profile.min_quality_score is not None:
            quality = _as_float(record.get("quality_score"), float("-inf"))
            if quality < profile.min_quality_score:
                _reject(record, "quality_below_threshold", source_ref)
                continue

        if text and (profile.block_pii or profile.redact_pii):
            spans = detect_pii_spans(text)
            if spans and profile.block_pii:
                _reject(record, "pii_detected", source_ref)
                continue
            if spans and profile.redact_pii:
                record = _redact_record_text_fields(record, profile.text_fields)
                text = _record_text(record, profile.text_fields)

        if profile.max_toxicity_score is not None and text:
            if toxicity_score(text) > profile.max_toxicity_score:
                _reject(record, "toxicity_above_threshold", source_ref)
                continue

        accepted.append(record)

    exact_removed = 0
    if profile.exact_dedup_enabled and accepted:
        deduped: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for row in accepted:
            key = _exact_dedup_key(row, profile.exact_dedup_fields)
            if key in seen:
                exact_removed += 1
                continue
            seen.add(key)
            deduped.append(row)
        accepted = deduped

    semantic_removed = 0
    if profile.semantic_dedup_enabled and accepted:
        accepted, semantic_removed = drop_semantic_duplicates(
            accepted,
            text_getter=lambda row: _record_text(row, profile.text_fields),
            similarity_threshold=profile.semantic_dedup_threshold,
            ngram_size=profile.semantic_dedup_ngram,
        )

    per_source_removed = 0
    if profile.max_records_per_source > 0 and accepted:
        kept: List[Dict[str, Any]] = []
        per_source: Dict[str, int] = {}
        for row in accepted:
            source_name = str(row.get("source", "unknown")).strip() or "unknown"
            count = per_source.get(source_name, 0)
            if count >= profile.max_records_per_source:
                per_source_removed += 1
                continue
            per_source[source_name] = count + 1
            kept.append(row)
        accepted = kept

    capped_removed = 0
    if profile.max_records > 0 and len(accepted) > profile.max_records:
        capped_removed = len(accepted) - profile.max_records
        if profile.shuffle_before_cap:
            rng = random.Random(profile.random_seed)
            shuffled = list(accepted)
            rng.shuffle(shuffled)
            accepted = shuffled[: profile.max_records]
        else:
            accepted = accepted[: profile.max_records]

    if profile.keep_fields:
        projected: List[Dict[str, Any]] = []
        for row in accepted:
            projected.append({k: row[k] for k in profile.keep_fields if k in row})
        accepted = projected

    oversized_removed = 0
    if profile.max_record_bytes > 0:
        kept: List[Dict[str, Any]] = []
        for row in accepted:
            size = len(json.dumps(row, ensure_ascii=False).encode("utf-8"))
            if size > profile.max_record_bytes:
                oversized_removed += 1
                continue
            kept.append(row)
        accepted = kept

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    rejected_path_text = ""
    if rejected_output_path is not None and str(rejected_output_path).strip():
        rejected_path = Path(rejected_output_path)
        rejected_path.parent.mkdir(parents=True, exist_ok=True)
        with rejected_path.open("w", encoding="utf-8") as f:
            for row in rejected:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rejected_path_text = str(rejected_path.resolve())

    source_counts: Dict[str, int] = {}
    for row in accepted:
        src = str(row.get("source", "unknown")).strip() or "unknown"
        source_counts[src] = source_counts.get(src, 0) + 1

    report: Dict[str, Any] = {
        "profile_path": str(Path(profile_path).resolve()),
        "input_records": sum(1 for _ in _iter_jsonl(input_paths)),
        "output_records": len(accepted),
        "rejected_records": len(rejected),
        "rejection_reasons": reasons,
        "dropped_exact_dedup": exact_removed,
        "dropped_semantic_dedup": semantic_removed,
        "dropped_max_records": capped_removed,
        "dropped_max_records_per_source": per_source_removed,
        "dropped_max_record_bytes": oversized_removed,
        "source_counts": source_counts,
        "output_path": str(output.resolve()),
        "rejected_output_path": rejected_path_text,
    }

    if report_path is not None and str(report_path).strip():
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report["report_path"] = str(report_file.resolve())

    return report

