"""Dataset lifecycle registry (version/freeze/rollback/lineage)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class DataLifecycleStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _read(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"datasets": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {"datasets": {}}
        if not isinstance(data, dict):
            data = {"datasets": {}}
        if not isinstance(data.get("datasets"), dict):
            data["datasets"] = {}
        return data

    def _write(self, payload: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def register_snapshot(
        self,
        *,
        dataset: str,
        uri: str,
        checksum: str,
        schema_version: str,
        metadata: Optional[Dict[str, Any]] = None,
        parent_version: str = "",
    ) -> str:
        state = self._read()
        root = state["datasets"].setdefault(dataset, {"versions": {}, "active_version": "", "frozen_version": ""})
        versions = root.setdefault("versions", {})
        base = f"v{_utc_ts()}"
        version = base
        idx = 1
        while version in versions:
            idx += 1
            version = f"{base}_{idx}"
        versions[version] = {
            "dataset": dataset,
            "version": version,
            "uri": uri,
            "checksum": checksum,
            "schema_version": schema_version,
            "created_at_utc": _utc_ts(),
            "parent_version": parent_version or "",
            "metadata": metadata or {},
            "status": "registered",
        }
        if not root.get("active_version"):
            root["active_version"] = version
        self._write(state)
        return version

    def freeze_snapshot(self, dataset: str, version: str) -> None:
        state = self._read()
        root = state["datasets"].get(dataset)
        if not isinstance(root, dict):
            raise KeyError(f"dataset not found: {dataset}")
        versions = root.get("versions", {})
        if version not in versions:
            raise KeyError(f"version not found: {dataset}:{version}")
        versions[version]["status"] = "frozen"
        root["frozen_version"] = version
        self._write(state)

    def set_active(self, dataset: str, version: str) -> None:
        state = self._read()
        root = state["datasets"].get(dataset)
        if not isinstance(root, dict):
            raise KeyError(f"dataset not found: {dataset}")
        versions = root.get("versions", {})
        if version not in versions:
            raise KeyError(f"version not found: {dataset}:{version}")
        root["active_version"] = version
        self._write(state)

    def rollback(self, dataset: str, version: str) -> None:
        self.set_active(dataset, version)

    def latest_frozen(self, dataset: str) -> str:
        state = self._read()
        root = state["datasets"].get(dataset, {})
        return str(root.get("frozen_version", ""))

    def lineage(self, dataset: str, version: str) -> List[str]:
        state = self._read()
        root = state["datasets"].get(dataset, {})
        versions = root.get("versions", {})
        out: List[str] = []
        cursor = version
        seen: set[str] = set()
        while cursor and cursor in versions and cursor not in seen:
            seen.add(cursor)
            out.append(cursor)
            parent = str(versions[cursor].get("parent_version", "")).strip()
            cursor = parent
        return out

