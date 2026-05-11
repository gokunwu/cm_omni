"""Data manifest validation tests."""

from __future__ import annotations

from pathlib import Path

from cm_omni.training.data_manifest import validate_data_manifest


def test_manifest_with_jsonl_required_fields_passes(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text('{"text":"hello","audio":"a.wav"}\n{"text":"world","audio":"b.wav"}\n', encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        f"""
version: 1
stage: talker
train:
  - path: {jsonl_path.as_posix()}
    format: jsonl
    required_fields: [text, audio]
eval: []
""".strip()
        + "\n",
        encoding="utf-8",
    )
    errors, warnings, summary = validate_data_manifest(manifest)
    assert errors == []
    assert summary["errors"] == 0
    assert warnings == []


def test_manifest_required_field_missing_fails(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text('{"text":"hello"}\n', encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        f"""
version: 1
stage: talker
train:
  - path: {jsonl_path.as_posix()}
    format: jsonl
    required_fields: [text, audio]
eval: []
""".strip()
        + "\n",
        encoding="utf-8",
    )
    errors, _, summary = validate_data_manifest(manifest)
    assert any("required field 'audio' missing" in item for item in errors)
    assert summary["errors"] >= 1


def test_manifest_s3_paths_skip_local_sampling() -> None:
    manifest = Path("configs/manifests/stage1_text_pretrain_3b_manifest.yaml")
    errors, warnings, summary = validate_data_manifest(manifest)
    assert errors == []
    assert warnings == []
    assert summary["stage"] == "text_pretrain"
