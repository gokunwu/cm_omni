"""One-shot offline governance bundle preparation.

Generate clean train/eval JSONL, rejected records, governance reports,
and a training manifest in one command.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml

from cm_omni.data_governance.offline.pipeline import run_offline_data_governance


@dataclass
class GovernanceBundleResult:
    stage: str
    output_dir: str
    manifest_path: str
    train_clean_path: str
    eval_clean_path: str
    train_report_path: str
    eval_report_path: str
    summary_path: str
    train_output_records: int
    eval_output_records: int


def _as_required_fields(value: Sequence[str] | None) -> List[str]:
    if value is None:
        return []
    out: List[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            out.append(text)
    return out


def prepare_governed_dataset_bundle(
    *,
    stage: str,
    train_inputs: Sequence[str | Path],
    eval_inputs: Sequence[str | Path],
    profile_path: str | Path,
    output_dir: str | Path,
    manifest_output_path: str | Path,
    required_fields: Sequence[str] | None = None,
) -> GovernanceBundleResult:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    train_clean = out / "train_clean.jsonl"
    eval_clean = out / "eval_clean.jsonl"
    train_rejected = out / "train_rejected.jsonl"
    eval_rejected = out / "eval_rejected.jsonl"
    train_report = out / "train_governance_report.json"
    eval_report = out / "eval_governance_report.json"

    train_result = run_offline_data_governance(
        input_paths=train_inputs,
        output_path=train_clean,
        profile_path=profile_path,
        rejected_output_path=train_rejected,
        report_path=train_report,
    )
    eval_result = run_offline_data_governance(
        input_paths=eval_inputs,
        output_path=eval_clean,
        profile_path=profile_path,
        rejected_output_path=eval_rejected,
        report_path=eval_report,
    )

    req_fields = _as_required_fields(required_fields)
    manifest: Dict[str, Any] = {
        "version": 1,
        "stage": stage,
        "train": [
            {
                "path": str(train_clean.resolve()),
                "format": "jsonl",
                "required_fields": req_fields,
            }
        ],
        "eval": [
            {
                "path": str(eval_clean.resolve()),
                "format": "jsonl",
                "required_fields": req_fields,
            }
        ],
        "governance": {
            "profile_path": str(Path(profile_path).resolve()),
            "train_report_path": str(train_report.resolve()),
            "eval_report_path": str(eval_report.resolve()),
            "train_rejected_path": str(train_rejected.resolve()),
            "eval_rejected_path": str(eval_rejected.resolve()),
        },
    }

    manifest_path = Path(manifest_output_path).resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")

    summary = {
        "stage": stage,
        "profile_path": str(Path(profile_path).resolve()),
        "output_dir": str(out),
        "manifest_path": str(manifest_path),
        "train": train_result,
        "eval": eval_result,
    }
    summary_path = out / "bundle_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return GovernanceBundleResult(
        stage=stage,
        output_dir=str(out),
        manifest_path=str(manifest_path),
        train_clean_path=str(train_clean.resolve()),
        eval_clean_path=str(eval_clean.resolve()),
        train_report_path=str(train_report.resolve()),
        eval_report_path=str(eval_report.resolve()),
        summary_path=str(summary_path.resolve()),
        train_output_records=int(train_result.get("output_records", 0)),
        eval_output_records=int(eval_result.get("output_records", 0)),
    )

