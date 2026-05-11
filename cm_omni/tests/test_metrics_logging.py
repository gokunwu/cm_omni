"""Metrics logging and best tracker tests."""

from __future__ import annotations

import json
from pathlib import Path

from cm_omni.training.metrics_logging import (
    BestMetricTracker,
    append_metrics_record,
    get_metric_value,
    write_metrics_summary,
)


def test_append_metrics_record_writes_jsonl(tmp_path: Path) -> None:
    output = tmp_path / "metrics.jsonl"
    append_metrics_record(
        output,
        {
            "stage": "text_pretrain",
            "step": 1,
            "total_loss": 1.23,
        },
    )
    lines = output.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["stage"] == "text_pretrain"
    assert payload["step"] == 1


def test_best_metric_tracker_update_and_restore() -> None:
    tracker = BestMetricTracker(metric_name="total_loss", mode="min")
    assert tracker.update(2.0, step=1) is True
    assert tracker.update(2.5, step=2) is False
    assert tracker.update(1.5, step=3) is True
    extra = tracker.to_extra()
    restored = BestMetricTracker.from_extra(extra, metric_name="total_loss", mode="min")
    assert restored.best_value == tracker.best_value
    assert restored.best_step == tracker.best_step


def test_get_metric_value_filters_invalid_values() -> None:
    assert get_metric_value({"total_loss": 1.0}, "total_loss") == 1.0
    assert get_metric_value({"total_loss": "bad"}, "total_loss") is None


def test_best_metric_tracker_respects_min_delta() -> None:
    tracker = BestMetricTracker(metric_name="total_loss", mode="min")
    assert tracker.update(10.0, step=1, min_delta=0.0) is True
    assert tracker.update(9.95, step=2, min_delta=0.1) is False
    assert tracker.update(9.8, step=3, min_delta=0.1) is True


def test_write_metrics_summary_outputs_json_and_md(tmp_path: Path) -> None:
    metrics_file = tmp_path / "metrics.jsonl"
    append_metrics_record(
        metrics_file,
        {"stage": "text_pretrain", "split": "train", "step": 1, "total_loss": 2.0},
    )
    append_metrics_record(
        metrics_file,
        {"stage": "text_pretrain", "split": "eval", "step": 1, "total_loss": 2.1},
    )
    append_metrics_record(
        metrics_file,
        {"stage": "text_pretrain", "split": "eval", "step": 2, "total_loss": 1.7},
    )

    summary = write_metrics_summary(
        metrics_path=metrics_file,
        stage_name="text_pretrain",
        best_metric="total_loss",
        best_mode="min",
    )

    assert summary["num_records"] == 3
    assert summary["num_eval_records"] == 2
    assert summary["best_eval"]["step"] == 2
    assert summary["best_eval"]["total_loss"] == 1.7
    assert (tmp_path / "metrics_summary.json").exists()
    assert (tmp_path / "metrics_summary.md").exists()
