"""Model release registry with promotion/rollback pointers."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class ModelReleaseRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _read(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"versions": {}, "channels": {}}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        if not isinstance(payload.get("versions"), dict):
            payload["versions"] = {}
        if not isinstance(payload.get("channels"), dict):
            payload["channels"] = {}
        return payload

    def _write(self, payload: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def register(self, *, artifact_path: str | Path, stage: str, metrics: Optional[Dict[str, Any]] = None) -> str:
        artifact = Path(artifact_path)
        if not artifact.exists():
            raise FileNotFoundError(f"artifact not found: {artifact}")
        payload = self._read()
        version = f"{stage}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        idx = 1
        base = version
        while version in payload["versions"]:
            idx += 1
            version = f"{base}_{idx}"
        payload["versions"][version] = {
            "version": version,
            "stage": stage,
            "artifact_path": str(artifact.resolve()),
            "sha256": _sha256(artifact),
            "metrics": metrics or {},
            "created_at_utc": _utc_iso(),
        }
        self._write(payload)
        return version

    def promote(self, *, version: str, channel: str) -> None:
        payload = self._read()
        if version not in payload["versions"]:
            raise KeyError(f"version not found: {version}")
        payload["channels"][channel] = version
        self._write(payload)

    def rollback(self, *, channel: str, previous_version: str) -> None:
        self.promote(version=previous_version, channel=channel)

    def current(self, channel: str) -> str:
        payload = self._read()
        return str(payload["channels"].get(channel, ""))

