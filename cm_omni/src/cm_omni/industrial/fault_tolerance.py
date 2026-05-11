"""Fault tolerance helpers for long-running distributed training."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

from cm_omni.training.checkpointing import latest_checkpoint_path


def write_heartbeat(path: str | Path, *, step: int, rank: int = 0) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "rank": int(rank),
        "time_unix": float(time.time()),
    }
    output.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def is_heartbeat_stale(path: str | Path, *, max_age_seconds: int, now_unix: float | None = None) -> bool:
    source = Path(path)
    if not source.exists():
        return True
    now_value = float(now_unix) if now_unix is not None else float(time.time())
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
        ts = float(payload.get("time_unix", 0.0))
    except Exception:
        return True
    return (now_value - ts) > float(max_age_seconds)


def build_resume_plan(save_dir: str | Path) -> Dict[str, Any]:
    latest = latest_checkpoint_path(save_dir)
    if latest is None:
        return {"can_resume": False, "checkpoint": "", "reason": "no checkpoint found"}
    return {"can_resume": True, "checkpoint": str(latest.resolve()), "reason": "latest checkpoint available"}

