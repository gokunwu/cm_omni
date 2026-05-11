"""Data governance tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cm_omni.data_governance import detect_pii_spans, toxicity_score
from cm_omni.modeling.configuration_cm_omni import load_cm_omni_config
from cm_omni.training.data_governance import apply_data_governance, validate_data_governance_profile
from cm_omni.training.data_pipeline import StageBatchConfig, build_stage_dataloader
from cm_omni.training.stage_config import load_stage_config


def test_validate_data_governance_profile_passes() -> None:
    profile = Path("configs/governance/stage1_text_pretrain_3b_governance.yaml")
    errors, warnings, summary = validate_data_governance_profile(profile)
    assert errors == []
    assert warnings == []
    assert summary["dedup_enabled"] is True


def test_apply_data_governance_filters_dedups_and_caps(tmp_path: Path) -> None:
    profile = tmp_path / "gov.yaml"
    profile.write_text(
        """
version: 1
filters:
  required_any_fields: [text]
  min_text_chars: 2
dedup:
  enabled: true
  fields: [text]
sampling:
  max_records: 1
  shuffle: false
  seed: 7
safety:
  block_pii: true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    records = [
        {"id": "a", "text": "ok"},
        {"id": "b", "text": "ok"},
        {"id": "c", "text": ""},
    ]
    governed, report = apply_data_governance(
        records,
        stage_name="text_pretrain",
        split="train",
        profile_path=str(profile),
        strict=True,
        report_dir=str(tmp_path / "reports"),
    )
    assert len(governed) == 1
    assert report["dropped_missing_fields"] == 1
    assert report["dropped_dedup"] == 1
    assert report["dropped_max_records"] == 0
    report_path = Path(report["report_path"])
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["output_records"] == 1


def test_apply_data_governance_strict_requires_profile() -> None:
    with pytest.raises(RuntimeError, match="data_governance_profile_path"):
        apply_data_governance(
            [{"text": "hello"}],
            stage_name="text_pretrain",
            split="train",
            strict=True,
        )


def test_advanced_pii_and_toxicity_helpers() -> None:
    assert detect_pii_spans("call me at 415-123-4567") != []
    assert toxicity_score("you are an idiot") > 0.0


def test_dataloader_with_strict_data_governance_writes_report(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text('{"text":"hello governance"}\n', encoding="utf-8")
    profile_path = tmp_path / "gov.yaml"
    profile_path.write_text(
        """
version: 1
filters:
  required_any_fields: [text]
  min_text_chars: 1
dedup:
  enabled: false
sampling:
  max_records: 0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    stage_cfg_path = tmp_path / "stage_cfg.yaml"
    stage_cfg_path.write_text(
        f"""
stage: text_pretrain
model_config: configs/model_tiny_debug.yaml
data:
  paths:
    - {jsonl_path.as_posix()}
runtime:
  enable_data_governance: true
  strict_data_governance: true
  data_governance_profile_path: {profile_path.as_posix()}
  data_governance_report_dir: {tmp_path.as_posix()}/reports
""".strip()
        + "\n",
        encoding="utf-8",
    )
    stage_cfg = load_stage_config(stage_cfg_path)
    model_cfg = load_cm_omni_config("configs/model_tiny_debug.yaml")
    loader, _ = build_stage_dataloader(
        stage_cfg=stage_cfg,
        model_cfg=model_cfg,
        stage_name="text_pretrain",
        batch_cfg=StageBatchConfig(batch_size=1, text_len=16),
    )
    assert loader is not None
    report_path = tmp_path / "reports" / "data_governance_text_pretrain_train.json"
    assert report_path.exists()
