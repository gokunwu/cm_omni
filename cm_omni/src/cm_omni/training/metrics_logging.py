"""Structured metrics logging and best-checkpoint tracking."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_value(v) for v in value]
    return value


def append_metrics_record(path: str | Path, record: Dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = _normalize_value(record)
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_metrics_records(path: str | Path) -> List[Dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    records: List[Dict[str, Any]] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            records.append(row)
    return records


def _best_record(records: List[Dict[str, Any]], metric_name: str, mode: str) -> Optional[Dict[str, Any]]:
    best: Optional[Dict[str, Any]] = None
    best_value: Optional[float] = None
    for row in records:
        value = get_metric_value(row, metric_name)
        if value is None:
            continue
        if best_value is None:
            best_value = value
            best = row
            continue
        better = value > best_value if mode == "max" else value < best_value
        if better:
            best_value = value
            best = row
    return best


def summarize_metrics_records(
    records: List[Dict[str, Any]],
    stage_name: str,
    best_metric: str,
    best_mode: str,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    train_rows = [r for r in records if str(r.get("split", "")) == "train"]
    eval_rows = [r for r in records if str(r.get("split", "")) == "eval"]
    best_eval = _best_record(eval_rows, metric_name=best_metric, mode=best_mode)

    summary: Dict[str, Any] = {
        "generated_at_utc": utc_now_iso(),
        "stage": stage_name,
        "num_records": len(records),
        "num_train_records": len(train_rows),
        "num_eval_records": len(eval_rows),
        "best_metric": best_metric,
        "best_mode": best_mode,
        "last_train": train_rows[-1] if train_rows else None,
        "last_eval": eval_rows[-1] if eval_rows else None,
        "best_eval": best_eval,
    }
    if extra:
        summary.update(extra)
    return _normalize_value(summary)


def write_metrics_summary(
    metrics_path: str | Path,
    stage_name: str,
    best_metric: str,
    best_mode: str,
    summary_json_path: str | Path | None = None,
    summary_md_path: str | Path | None = None,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    records = read_metrics_records(metrics_path)
    summary = summarize_metrics_records(
        records=records,
        stage_name=stage_name,
        best_metric=best_metric,
        best_mode=best_mode,
        extra=extra,
    )

    metrics_file = Path(metrics_path)
    json_path = Path(summary_json_path) if summary_json_path is not None else metrics_file.with_name("metrics_summary.json")
    md_path = Path(summary_md_path) if summary_md_path is not None else metrics_file.with_name("metrics_summary.md")

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# {stage_name} Metrics Summary",
        "",
        f"- generated_at_utc: `{summary.get('generated_at_utc')}`",
        f"- num_records: `{summary.get('num_records')}`",
        f"- num_train_records: `{summary.get('num_train_records')}`",
        f"- num_eval_records: `{summary.get('num_eval_records')}`",
        f"- best_metric: `{best_metric}` ({best_mode})",
        "",
        "## Last Train",
        "",
        f"`{json.dumps(summary.get('last_train'), ensure_ascii=False)}`",
        "",
        "## Last Eval",
        "",
        f"`{json.dumps(summary.get('last_eval'), ensure_ascii=False)}`",
        "",
        "## Best Eval",
        "",
        f"`{json.dumps(summary.get('best_eval'), ensure_ascii=False)}`",
        "",
    ]
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return summary


def get_metric_value(metrics: Dict[str, Any], metric_name: str) -> float | None:
    value = metrics.get(metric_name)
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


@dataclass
class BestMetricTracker:
    metric_name: str
    mode: str = "min"
    best_value: float | None = None
    best_step: int = 0

    def is_better(self, value: float, min_delta: float = 0.0) -> bool:
        if self.best_value is None:
            return True
        if self.mode == "max":
            return value > (self.best_value + min_delta)
        return value < (self.best_value - min_delta)

    def update(self, value: float, step: int, min_delta: float = 0.0) -> bool:
        if not self.is_better(value, min_delta=min_delta):
            return False
        self.best_value = value
        self.best_step = step
        return True

    @classmethod
    def from_extra(
        cls,
        extra: Dict[str, Any] | None,
        metric_name: str,
        mode: str,
    ) -> "BestMetricTracker":
        tracker = cls(metric_name=metric_name, mode=mode)
        if not isinstance(extra, dict):
            return tracker
        if str(extra.get("best_metric_name", metric_name)) != metric_name:
            return tracker
        if str(extra.get("best_metric_mode", mode)) != mode:
            return tracker
        raw_value = extra.get("best_metric_value")
        raw_step = extra.get("best_metric_step")
        try:
            tracker.best_value = float(raw_value) if raw_value is not None else None
        except (TypeError, ValueError):
            tracker.best_value = None
        try:
            tracker.best_step = int(raw_step) if raw_step is not None else 0
        except (TypeError, ValueError):
            tracker.best_step = 0
        return tracker

    def to_extra(self) -> Dict[str, Any]:
        return {
            "best_metric_name": self.metric_name,
            "best_metric_mode": self.mode,
            "best_metric_value": self.best_value,
            "best_metric_step": self.best_step,
        }
