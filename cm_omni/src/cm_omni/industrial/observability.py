"""Observability helpers (structured health + alert logs)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_health_event(path: str | Path, event: Mapping[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(event)
    payload.setdefault("time_utc", _utc_now_iso())
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def append_alert(path: str | Path, level: str, message: str, payload: Mapping[str, Any] | None = None) -> None:
    event = {
        "time_utc": _utc_now_iso(),
        "level": str(level),
        "message": str(message),
        "payload": dict(payload or {}),
    }
    append_health_event(path, event)


def evaluate_alert_rules(metrics: Mapping[str, Any], rules: Sequence[Mapping[str, Any]]) -> List[str]:
    alerts: List[str] = []
    for rule in rules:
        metric = str(rule.get("metric", "")).strip()
        op = str(rule.get("op", "")).strip()
        threshold = rule.get("threshold")
        if not metric or threshold is None:
            continue
        try:
            value = float(metrics.get(metric))
            th = float(threshold)
        except (TypeError, ValueError):
            continue
        fired = False
        if op == ">":
            fired = value > th
        elif op == ">=":
            fired = value >= th
        elif op == "<":
            fired = value < th
        elif op == "<=":
            fired = value <= th
        if fired:
            alerts.append(f"{metric} {op} {th} (actual={value})")
    return alerts

