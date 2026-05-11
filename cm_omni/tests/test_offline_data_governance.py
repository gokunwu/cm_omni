"""Offline governance pipeline tests."""

from __future__ import annotations

import json
from pathlib import Path

from cm_omni.data_governance.offline import run_offline_data_governance


def test_offline_governance_filters_and_outputs(tmp_path: Path) -> None:
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(
        "\n".join(
            [
                '{"id":"a","source":"s1","text":"hello world"}',
                '{"id":"b","source":"s1","text":"call me at 415-123-4567"}',
                '{"id":"c","source":"s2","text":"x"}',
                '{"id":"d","source":"s2","text":"hello world"}',
                '{"id":"e","source":"blocked","text":"normal text"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        """
version: 1
offline:
  schema:
    required_fields: [id, source]
    text_fields: [text]
  filters:
    min_text_chars: 2
    blocked_sources: [blocked]
  safety:
    block_pii: false
    redact_pii: true
    max_toxicity_score: 1.0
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
    output = tmp_path / "clean.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    report_path = tmp_path / "report.json"
    report = run_offline_data_governance(
        input_paths=[input_path],
        output_path=output,
        profile_path=profile,
        rejected_output_path=rejected,
        report_path=report_path,
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert all("[PII]" in row["text"] or row["id"] == "a" for row in rows)
    assert report["rejection_reasons"]["text_too_short"] == 1
    assert report["rejection_reasons"]["source_blocked"] == 1
    assert report["dropped_exact_dedup"] == 1
    assert report_path.exists()
    assert rejected.exists()


def test_offline_governance_sampling_caps(tmp_path: Path) -> None:
    input_path = tmp_path / "input.jsonl"
    input_lines = []
    for idx in range(10):
        src = "s1" if idx < 8 else "s2"
        input_lines.append(json.dumps({"id": f"id_{idx}", "source": src, "text": f"text sample {idx}"}))
    input_path.write_text("\n".join(input_lines) + "\n", encoding="utf-8")

    profile = tmp_path / "profile.yaml"
    profile.write_text(
        """
version: 1
offline:
  schema:
    required_fields: [id, source]
    text_fields: [text]
  filters:
    min_text_chars: 2
  dedup:
    exact_enabled: false
    semantic_enabled: false
  sampling:
    max_records: 4
    max_records_per_source: 2
    shuffle: false
  output:
    normalize_whitespace: false
""".strip()
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "clean.jsonl"
    report = run_offline_data_governance(
        input_paths=[input_path],
        output_path=output,
        profile_path=profile,
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) <= 4
    source_counts = {}
    for row in rows:
        source_counts[row["source"]] = source_counts.get(row["source"], 0) + 1
    assert max(source_counts.values()) <= 2
    assert report["dropped_max_records_per_source"] >= 1

