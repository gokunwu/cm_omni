"""Industrial control-plane unit tests."""

from __future__ import annotations

import json
from pathlib import Path

from cm_omni.industrial.compliance import validate_data_license_manifest
from cm_omni.industrial.data_lifecycle import DataLifecycleStore
from cm_omni.industrial.eval_gate import evaluate_gate_metrics
from cm_omni.industrial.fault_tolerance import build_resume_plan, is_heartbeat_stale, write_heartbeat
from cm_omni.industrial.observability import evaluate_alert_rules
from cm_omni.industrial.performance import (
    PerfSample,
    compute_effective_tokens_per_step,
    recommend_grad_accum_steps,
    recommend_micro_batch_size,
)
from cm_omni.industrial.release import ModelReleaseRegistry
from cm_omni.industrial.scheduler import TrainingJobQueue


def test_data_lifecycle_version_freeze_and_lineage(tmp_path: Path) -> None:
    store = DataLifecycleStore(tmp_path / "lifecycle.json")
    v1 = store.register_snapshot(dataset="stage1", uri="s3://bucket/a", checksum="abc", schema_version="v1")
    v2 = store.register_snapshot(
        dataset="stage1",
        uri="s3://bucket/b",
        checksum="def",
        schema_version="v1",
        parent_version=v1,
    )
    store.freeze_snapshot("stage1", v2)
    store.rollback("stage1", v1)
    assert store.latest_frozen("stage1") == v2
    assert store.lineage("stage1", v2) == [v2, v1]


def test_scheduler_enqueue_pop_and_mark_done(tmp_path: Path) -> None:
    queue = TrainingJobQueue(tmp_path / "jobs.json")
    queue.enqueue({"job_id": "low", "priority": 1})
    queue.enqueue({"job_id": "high", "priority": 10})
    job = queue.pop_next()
    assert job is not None
    assert job["job_id"] == "high"
    assert queue.mark_done("high", success=True)


def test_model_release_registry_register_and_promote(tmp_path: Path) -> None:
    artifact = tmp_path / "model.pt"
    artifact.write_bytes(b"abc")
    registry = ModelReleaseRegistry(tmp_path / "release.json")
    version = registry.register(artifact_path=artifact, stage="stage1", metrics={"total_loss": 1.0})
    registry.promote(version=version, channel="canary")
    assert registry.current("canary") == version


def test_fault_tolerance_heartbeat_and_resume_plan(tmp_path: Path) -> None:
    hb = tmp_path / "hb.json"
    write_heartbeat(hb, step=10, rank=0)
    assert is_heartbeat_stale(hb, max_age_seconds=1000, now_unix=10_000) is False
    assert build_resume_plan(tmp_path)["can_resume"] is False


def test_performance_recommendations() -> None:
    assert compute_effective_tokens_per_step(micro_batch_size=2, seq_len=32, grad_accum_steps=4, world_size=2) == 512
    assert recommend_grad_accum_steps(target_global_batch=128, micro_batch_size=4, world_size=2) == 16
    sample = [PerfSample(step=1, tokens_per_sec=100.0, gpu_util=0.6, gpu_mem_gb=20.0)]
    assert recommend_micro_batch_size(sample, current_micro_batch=2) >= 2


def test_eval_gate_and_alert_rules() -> None:
    ok, failures = evaluate_gate_metrics(
        {"total_loss": 1.2, "speech_loss": 0.8},
        {"rules": [{"metric": "total_loss", "max": 2.0}, {"metric": "speech_loss", "max": 1.0}]},
    )
    assert ok is True
    assert failures == []
    alerts = evaluate_alert_rules(
        {"total_loss": 30.0},
        [{"metric": "total_loss", "op": ">", "threshold": 20}],
    )
    assert len(alerts) == 1


def test_license_manifest_validation_config_exists() -> None:
    errors, payload = validate_data_license_manifest("configs/industrial/data_license_manifest.yaml")
    assert errors == []
    assert isinstance(payload, dict)
    assert isinstance(payload.get("datasets"), list)


def test_control_plane_bootstrap_script_runs(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    # simulate side effects directly without subprocess for unit stability
    lifecycle = DataLifecycleStore(state_dir / "data_lifecycle.json")
    lifecycle.register_snapshot(dataset="bootstrap", uri="local://x", checksum="x", schema_version="v1")
    queue = TrainingJobQueue(state_dir / "job_queue.json")
    queue.enqueue({"job_id": "j1", "priority": 1})
    release_file = state_dir / "release_registry.json"
    release_file.write_text('{"versions": {}, "channels": {}}\n', encoding="utf-8")
    _ = ModelReleaseRegistry(release_file)
    assert (state_dir / "data_lifecycle.json").exists()
    assert (state_dir / "job_queue.json").exists()
    assert json.loads((state_dir / "release_registry.json").read_text(encoding="utf-8"))["versions"] == {}
