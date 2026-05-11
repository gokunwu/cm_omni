"""Runtime utility tests."""

from __future__ import annotations

import torch

from cm_omni.training.runtime_utils import build_warmup_decay_scheduler, resolve_amp_dtype


def test_resolve_amp_dtype() -> None:
    assert resolve_amp_dtype("bf16") == torch.bfloat16
    assert resolve_amp_dtype("fp16") == torch.float16
    assert resolve_amp_dtype("fp32") is None


def test_warmup_decay_scheduler_reduces_lr() -> None:
    param = torch.nn.Parameter(torch.tensor(1.0))
    optim = torch.optim.AdamW([param], lr=1e-3)
    sched = build_warmup_decay_scheduler(
        optimizer=optim,
        total_steps=10,
        warmup_steps=2,
        min_lr=1e-4,
        base_lr=1e-3,
    )
    assert sched is not None

    lrs = []
    for _ in range(10):
        optim.step()
        sched.step()
        lrs.append(optim.param_groups[0]["lr"])

    assert lrs[0] > 0
    assert lrs[-1] <= lrs[0]
    assert lrs[-1] >= 1e-4 - 1e-8
