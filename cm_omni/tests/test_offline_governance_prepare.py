"""One-click governed dataset bundle preparation tests."""

from __future__ import annotations

from pathlib import Path

import yaml

from cm_omni.data_governance.offline import prepare_governed_dataset_bundle
from cm_omni.training.data_manifest import validate_data_manifest


def test_prepare_governed_dataset_bundle_generates_manifest_and_artifacts(tmp_path: Path) -> None:
    train_in = tmp_path / "train.jsonl"
    eval_in = tmp_path / "eval.jsonl"
    train_in.write_text('{"id":"t1","source":"s1","text":"hello train"}\n', encoding="utf-8")
    eval_in.write_text('{"id":"e1","source":"s1","text":"hello eval"}\n', encoding="utf-8")

    profile = tmp_path / "offline_profile.yaml"
    profile.write_text(
        """
version: 1
offline:
  schema:
    required_fields: [id, source]
    text_fields: [text]
  filters:
    min_text_chars: 2
  safety:
    block_pii: false
    redact_pii: false
  dedup:
    exact_enabled: true
    exact_fields: [text]
    semantic_enabled: false
  sampling:
    max_records: 0
    max_records_per_source: 0
    shuffle: false
  output:
    normalize_whitespace: true
""".strip()
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "bundle"
    manifest = tmp_path / "bundle_manifest.yaml"
    result = prepare_governed_dataset_bundle(
        stage="omni_pretrain",
        train_inputs=[train_in],
        eval_inputs=[eval_in],
        profile_path=profile,
        output_dir=out_dir,
        manifest_output_path=manifest,
        required_fields=["text"],
    )
    assert Path(result.train_clean_path).exists()
    assert Path(result.eval_clean_path).exists()
    assert Path(result.manifest_path).exists()
    assert Path(result.summary_path).exists()
    assert result.train_output_records == 1
    assert result.eval_output_records == 1

    manifest_payload = yaml.safe_load(Path(result.manifest_path).read_text(encoding="utf-8"))
    assert manifest_payload["stage"] == "omni_pretrain"
    assert manifest_payload["train"][0]["format"] == "jsonl"
    assert manifest_payload["train"][0]["required_fields"] == ["text"]

    errors, warnings, _summary = validate_data_manifest(result.manifest_path)
    assert errors == []
    assert warnings == []

