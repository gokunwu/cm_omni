#!/usr/bin/env python3
"""Bootstrap industrial control-plane state files."""

from __future__ import annotations

import argparse
from pathlib import Path

from cm_omni.industrial.data_lifecycle import DataLifecycleStore
from cm_omni.industrial.release import ModelReleaseRegistry
from cm_omni.industrial.scheduler import TrainingJobQueue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap CM-Omni industrial control-plane files")
    parser.add_argument("--state-dir", default="ops/state")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state_dir = Path(args.state_dir).resolve()
    state_dir.mkdir(parents=True, exist_ok=True)

    lifecycle = DataLifecycleStore(state_dir / "data_lifecycle.json")
    lifecycle.register_snapshot(
        dataset="bootstrap",
        uri="local://bootstrap",
        checksum="bootstrap",
        schema_version="v1",
        metadata={"note": "initial control-plane state"},
    )

    queue = TrainingJobQueue(state_dir / "job_queue.json")
    queue.enqueue(
        {
            "job_id": "bootstrap-smoke",
            "priority": 0,
            "stage": "text_pretrain",
            "config": "configs/stage1_text_pretrain_3b.yaml",
        }
    )

    release_path = state_dir / "release_registry.json"
    if not release_path.exists():
        release_path.write_text('{"versions": {}, "channels": {}}\n', encoding="utf-8")
    _ = ModelReleaseRegistry(release_path)

    print(f"[industrial-bootstrap] state_dir={state_dir}")
    print("[industrial-bootstrap] initialized data_lifecycle.json/job_queue.json/release_registry.json")


if __name__ == "__main__":
    main()
