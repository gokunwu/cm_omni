"""Lightweight persistent training job queue."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrainingJobQueue:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _read(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"pending": [], "running": [], "completed": [], "failed": []}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        for key in ("pending", "running", "completed", "failed"):
            if not isinstance(payload.get(key), list):
                payload[key] = []
        return payload

    def _write(self, payload: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def enqueue(self, job: Dict[str, Any]) -> None:
        payload = self._read()
        pending = payload["pending"]
        pending.append(dict(job))
        pending.sort(key=lambda item: (-int(item.get("priority", 0)), str(item.get("job_id", ""))))
        self._write(payload)

    def pop_next(self) -> Optional[Dict[str, Any]]:
        payload = self._read()
        pending = payload["pending"]
        if not pending:
            return None
        job = pending.pop(0)
        payload["running"].append(job)
        self._write(payload)
        return job

    def mark_done(self, job_id: str, *, success: bool, reason: str = "") -> bool:
        payload = self._read()
        running: List[Dict[str, Any]] = payload["running"]
        idx = -1
        for i, item in enumerate(running):
            if str(item.get("job_id", "")) == str(job_id):
                idx = i
                break
        if idx < 0:
            return False
        job = running.pop(idx)
        job["reason"] = reason
        if success:
            payload["completed"].append(job)
        else:
            payload["failed"].append(job)
        self._write(payload)
        return True

