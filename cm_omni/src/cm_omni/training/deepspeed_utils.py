"""DeepSpeed utility wrappers with safe fallback on unsupported environments."""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from torch import nn

try:  # pragma: no cover - optional dependency
    import deepspeed  # type: ignore
except Exception:  # pragma: no cover
    deepspeed = None


def is_linux_gpu_env() -> bool:
    """Return True only when running on Linux with CUDA available."""
    return platform.system() == "Linux" and torch.cuda.is_available()


def can_enable_deepspeed() -> bool:
    """Check if deepspeed can be used in current environment."""
    return is_linux_gpu_env() and deepspeed is not None


def load_deepspeed_config(path: str | Path) -> dict[str, Any]:
    """Load DeepSpeed JSON config file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("DeepSpeed config root must be an object.")
    return data


def initialize_deepspeed(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    model_parameters: Any,
    config_path: str | Path,
    strict: bool = False,
    zero_overrides: dict[str, bool] | None = None,
) -> Tuple[Optional[Any], Any]:
    """Initialize deepspeed engine or return original objects as fallback."""
    if not can_enable_deepspeed():
        message = "DeepSpeed requested but unavailable (requires Linux+CUDA+deepspeed)."
        if strict:
            raise RuntimeError(message)
        warnings.warn(f"{message} Using plain PyTorch.", stacklevel=2)
        return None, optimizer

    ds_config = load_deepspeed_config(config_path)
    if zero_overrides:
        zero_cfg = ds_config.get("zero_optimization")
        if isinstance(zero_cfg, dict):
            for key, value in zero_overrides.items():
                if key in zero_cfg and isinstance(value, bool):
                    zero_cfg[key] = value
    try:
        engine, opt, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            model_parameters=model_parameters,
            config=ds_config,
        )
    except Exception as exc:
        if strict:
            raise RuntimeError(f"DeepSpeed initialization failed: {exc!r}") from exc
        warnings.warn(f"DeepSpeed initialization failed ({exc!r}). Falling back to plain PyTorch.", stacklevel=2)
        return None, optimizer
    return engine, opt
