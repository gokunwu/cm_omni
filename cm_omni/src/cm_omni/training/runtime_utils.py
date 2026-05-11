"""Runtime helpers for precision and LR scheduling."""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from typing import Any, Optional

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.optim import AdamW


class TokenWarmupDecayScheduler:
    """Token-based warmup+cosine LR scheduler for large-scale training."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_tokens: int,
        warmup_tokens: int,
        min_lr: float,
        base_lr: float,
    ) -> None:
        self.optimizer = optimizer
        self.total_tokens = max(1, int(total_tokens))
        self.warmup_tokens = max(0, int(warmup_tokens))
        self.min_lr = float(min_lr)
        self.base_lr = max(float(base_lr), 1e-12)
        self.tokens = 0
        self.base_lrs = [float(group.get("lr", self.base_lr)) for group in optimizer.param_groups]
        self._set_scale(0.0)

    def _scale(self, tokens: int) -> float:
        min_ratio = max(0.0, min(self.min_lr / self.base_lr, 1.0))
        if self.warmup_tokens > 0 and tokens < self.warmup_tokens:
            return max((tokens + 1) / self.warmup_tokens, 1e-8)
        remain = max(self.total_tokens - self.warmup_tokens, 1)
        progress = min(max((tokens - self.warmup_tokens) / remain, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    def _set_scale(self, tokens: int) -> None:
        scale = self._scale(tokens)
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = max(base * scale, 0.0)

    def step_tokens(self, tokens_delta: int) -> None:
        self.tokens = min(self.total_tokens, self.tokens + max(0, int(tokens_delta)))
        self._set_scale(self.tokens)

    def step(self) -> None:
        # Compatibility no-op for step-based callers.
        self.step_tokens(0)

    def state_dict(self) -> dict[str, Any]:
        return {"tokens": self.tokens}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.tokens = max(0, int(state_dict.get("tokens", 0)))
        self._set_scale(self.tokens)


def resolve_amp_dtype(precision: str) -> Optional[torch.dtype]:
    normalized = precision.strip().lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    return None


def build_autocast_context(device: torch.device, precision: str) -> Any:
    amp_dtype = resolve_amp_dtype(precision)
    if device.type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def build_grad_scaler(device: torch.device, precision: str) -> torch.amp.GradScaler:
    use_scaler = device.type == "cuda" and resolve_amp_dtype(precision) == torch.float16
    return torch.amp.GradScaler("cuda", enabled=use_scaler)


def build_optimizer_param_groups(
    model: nn.Module,
    *,
    weight_decay: float,
    no_decay_for_bias_and_norm: bool = True,
) -> list[dict[str, Any]]:
    if not no_decay_for_bias_and_norm:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": float(weight_decay)}]

    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lowered = name.lower()
        if lowered.endswith(".bias") or "norm" in lowered or "ln" in lowered or "rmsnorm" in lowered:
            no_decay.append(param)
        else:
            decay.append(param)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def validate_optimizer_param_groups(model: nn.Module, param_groups: list[dict[str, Any]]) -> None:
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    seen: set[int] = set()
    for group in param_groups:
        for param in group.get("params", []):
            pid = id(param)
            if pid in seen:
                raise RuntimeError("optimizer param groups contain duplicated parameter references")
            seen.add(pid)
    missing = expected.difference(seen)
    extra = seen.difference(expected)
    if missing:
        raise RuntimeError(f"optimizer param groups missing {len(missing)} trainable parameters")
    if extra:
        raise RuntimeError(f"optimizer param groups include {len(extra)} unexpected parameters")


class StepProfiler:
    """Lightweight step profiler for throughput and phase timing."""

    def __init__(self) -> None:
        self._times: dict[str, float] = {}
        self._last_start: float = 0.0
        self._last_name: str = ""
        self._step_start: float = 0.0

    def start_step(self) -> None:
        self._times = {}
        now = time.perf_counter()
        self._step_start = now
        self._last_start = now
        self._last_name = "step"

    def mark(self, phase: str) -> None:
        now = time.perf_counter()
        if self._last_name:
            self._times[self._last_name] = self._times.get(self._last_name, 0.0) + (now - self._last_start)
        self._last_name = phase
        self._last_start = now

    def end_step(self) -> dict[str, float]:
        self.mark("")
        total = max(1e-9, time.perf_counter() - self._step_start)
        out = dict(self._times)
        out["total"] = total
        return out


def estimate_grad_norm(parameters: list[nn.Parameter], norm_type: float = 2.0) -> float:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    if norm_type == float("inf"):
        return float(max(g.detach().abs().max().item() for g in grads))
    total = torch.zeros((), device=grads[0].device, dtype=torch.float32)
    for g in grads:
        total += g.detach().float().norm(norm_type).pow(norm_type)
    return float(total.pow(1.0 / norm_type).item())


def build_adamw_optimizer(
    param_groups: list[dict[str, Any]],
    *,
    lr: float,
    betas: tuple[float, float],
    fused: bool = False,
) -> torch.optim.Optimizer:
    if fused and torch.cuda.is_available():
        try:
            return AdamW(param_groups, lr=lr, betas=betas, fused=True)
        except Exception:
            pass
    return AdamW(param_groups, lr=lr, betas=betas)


def build_warmup_decay_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr: float,
    base_lr: float,
    schedule_unit: str = "steps",
    total_tokens: int = 0,
    warmup_tokens: int = 0,
) -> Optional[Any]:
    if schedule_unit.strip().lower() == "tokens":
        if total_tokens <= 0:
            return None
        return TokenWarmupDecayScheduler(
            optimizer,
            total_tokens=total_tokens,
            warmup_tokens=warmup_tokens,
            min_lr=min_lr,
            base_lr=base_lr,
        )

    if total_steps <= 0:
        return None
    if not hasattr(optimizer, "param_groups"):
        return None
    if not optimizer.param_groups:
        return None

    base = max(float(base_lr), 1e-12)
    min_ratio = max(0.0, min(float(min_lr) / base, 1.0))
    warmup = max(0, int(warmup_steps))
    total = max(1, int(total_steps))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return max((step + 1) / warmup, 1e-8)

        remain = max(total - warmup, 1)
        progress = min(max((step - warmup) / remain, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)
