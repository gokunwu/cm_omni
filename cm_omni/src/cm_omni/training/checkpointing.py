"""Checkpoint save/load helpers."""

from __future__ import annotations

import random
import shutil
import hashlib
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn

try:  # pragma: no cover - optional in minimal runtime
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore


@dataclass
class ResumeResult:
    path: Path
    payload: Dict[str, Any]


def _to_cpu_snapshot(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_snapshot(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_snapshot(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_snapshot(v) for v in obj)
    return obj


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_sha256_sidecar(path: Path) -> None:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    sidecar.write_text(_file_sha256(path) + "\n", encoding="utf-8")


def _verify_sha256_sidecar(path: Path, *, strict: bool = False) -> None:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.exists():
        if strict:
            raise RuntimeError(f"Checkpoint integrity sidecar missing: {sidecar}")
        return
    expected = sidecar.read_text(encoding="utf-8").strip()
    actual = _file_sha256(path)
    if expected != actual:
        raise RuntimeError(f"Checkpoint SHA256 mismatch: expected={expected} actual={actual}")


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
    }
    try:
        if np is not None:
            state["numpy"] = np.random.get_state()
    except Exception:
        pass

    if torch.cuda.is_available():
        try:
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state and np is not None:
        try:
            np.random.set_state(state["numpy"])
        except Exception:
            pass
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        except Exception:
            pass


def latest_checkpoint_path(save_dir: str | Path) -> Optional[Path]:
    directory = Path(save_dir)
    latest = directory / "latest.pt"
    if latest.exists():
        return latest

    candidates = sorted(directory.glob("step_*.pt"))
    if not candidates:
        return None
    return candidates[-1]


def resolve_resume_checkpoint(resume: str | None, save_dir: str | Path) -> Optional[Path]:
    if resume is None:
        return None
    text = resume.strip()
    if not text:
        return None
    if text.lower() == "latest":
        return latest_checkpoint_path(save_dir)
    return Path(text)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    extra: Dict[str, Any] | None = None,
    save_latest: bool = True,
    should_write: bool = True,
    model_state_dict: Dict[str, Any] | None = None,
    include_optimizer_state: bool = True,
    include_scheduler_state: bool = True,
    include_scaler_state: bool = True,
) -> None:
    """Save model and full training state."""
    if not should_write:
        return
    checkpoint = {
        "model": model_state_dict if model_state_dict is not None else model.state_dict(),
        "step": step,
        "extra": extra or {},
        "rng_state": _capture_rng_state(),
    }
    if include_optimizer_state:
        checkpoint["optimizer"] = optimizer.state_dict()
    if scheduler is not None and include_scheduler_state:
        checkpoint["scheduler"] = scheduler.state_dict()
    if scaler is not None and include_scaler_state:
        checkpoint["scaler"] = scaler.state_dict()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(output)
    _write_sha256_sidecar(output)

    if save_latest:
        latest = output.parent / "latest.pt"
        if latest.resolve() != output.resolve():
            shutil.copy2(output, latest)


def build_checkpoint_payload(
    *,
    model_state_dict: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    step: int,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    extra: Dict[str, Any] | None = None,
    include_rng_state: bool = True,
    include_optimizer_state: bool = True,
    include_scheduler_state: bool = True,
    include_scaler_state: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": _to_cpu_snapshot(model_state_dict),
        "step": int(step),
        "extra": extra or {},
    }
    if include_optimizer_state:
        payload["optimizer"] = _to_cpu_snapshot(optimizer.state_dict())
    if include_rng_state:
        payload["rng_state"] = _capture_rng_state()
    if scheduler is not None and include_scheduler_state:
        payload["scheduler"] = _to_cpu_snapshot(scheduler.state_dict())
    if scaler is not None and include_scaler_state:
        payload["scaler"] = _to_cpu_snapshot(scaler.state_dict())
    return payload


def write_checkpoint_payload(path: str | Path, payload: Dict[str, Any], *, save_latest: bool = True) -> Dict[str, Any]:
    started = time.perf_counter()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(output)
    _write_sha256_sidecar(output)
    if save_latest:
        latest = output.parent / "latest.pt"
        if latest.resolve() != output.resolve():
            shutil.copy2(output, latest)
    elapsed = max(1e-9, time.perf_counter() - started)
    size_bytes = int(output.stat().st_size) if output.exists() else 0
    return {"path": str(output), "elapsed_sec": elapsed, "size_bytes": size_bytes, "mbps": (size_bytes / 1_048_576.0) / elapsed}


class AsyncCheckpointWriter:
    """Single-thread checkpoint writer skeleton for overlapping disk IO."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self._pool = ThreadPoolExecutor(max_workers=1) if self.enabled else None
        self._last_future: Future[Any] | None = None
        self._last_stats: Dict[str, Any] | None = None

    def submit(self, path: str | Path, payload: Dict[str, Any], *, save_latest: bool = True) -> None:
        if not self.enabled:
            self._last_stats = write_checkpoint_payload(path, payload, save_latest=save_latest)
            return
        assert self._pool is not None
        self.wait()
        self._last_future = self._pool.submit(write_checkpoint_payload, path, payload, save_latest=save_latest)

    def wait(self) -> None:
        if self._last_future is not None:
            result = self._last_future.result()
            if isinstance(result, dict):
                self._last_stats = result
            self._last_future = None

    def last_stats(self) -> Dict[str, Any] | None:
        return self._last_stats

    def close(self) -> None:
        self.wait()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
    restore_rng: bool = True,
    validate_integrity: bool = True,
    strict_integrity: bool = False,
) -> Dict[str, Any]:
    """Load checkpoint and restore model/training state."""
    checkpoint_path = Path(path)
    if validate_integrity:
        _verify_sha256_sidecar(checkpoint_path, strict=strict_integrity)
    try:
        payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - for older torch versions
        payload = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(payload["model"], strict=strict)
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and "scheduler" in payload:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and "scaler" in payload:
        scaler.load_state_dict(payload["scaler"])
    if restore_rng and "rng_state" in payload:
        rng_state = payload["rng_state"]
        if isinstance(rng_state, dict):
            _restore_rng_state(rng_state)
    return payload
