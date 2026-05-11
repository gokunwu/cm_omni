"""Evaluation gate checks for release blocking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import yaml


def load_eval_gate(path: str | Path) -> Dict[str, Any]:
    source = Path(path)
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Eval gate root must be mapping: {source}")
    return data


def evaluate_gate_metrics(metrics: Mapping[str, Any], gate: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    rules = gate.get("rules", [])
    if not isinstance(rules, list):
        raise TypeError("eval gate 'rules' must be a list")
    failures: List[str] = []
    for item in rules:
        if not isinstance(item, dict):
            continue
        name = str(item.get("metric", "")).strip()
        if not name:
            continue
        value = metrics.get(name)
        min_value = item.get("min")
        max_value = item.get("max")
        try:
            f_value = float(value)
        except (TypeError, ValueError):
            failures.append(f"missing or invalid metric: {name}")
            continue
        if min_value is not None:
            try:
                f_min = float(min_value)
            except (TypeError, ValueError):
                failures.append(f"invalid min threshold for {name}")
            else:
                if f_value < f_min:
                    failures.append(f"{name}={f_value} < min {f_min}")
        if max_value is not None:
            try:
                f_max = float(max_value)
            except (TypeError, ValueError):
                failures.append(f"invalid max threshold for {name}")
            else:
                if f_value > f_max:
                    failures.append(f"{name}={f_value} > max {f_max}")
    return len(failures) == 0, failures


def evaluate_gate_summary_file(summary_json_path: str | Path, gate_path: str | Path) -> Tuple[bool, List[str]]:
    summary = json.loads(Path(summary_json_path).read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise TypeError("summary json must be a mapping")
    gate = load_eval_gate(gate_path)
    return evaluate_gate_metrics(summary, gate)

