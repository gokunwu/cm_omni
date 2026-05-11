"""Checkpoint save/resume tests."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

from cm_omni.training.checkpointing import (
    latest_checkpoint_path,
    load_checkpoint,
    resolve_resume_checkpoint,
    save_checkpoint,
)
from cm_omni.training.runtime_utils import build_grad_scaler, build_warmup_decay_scheduler


def _assert_numpy_state_equal(left, right) -> None:
    assert left[0] == right[0]
    assert left[2:] == right[2:]
    assert (left[1] == right[1]).all()


def test_latest_checkpoint_resolution(tmp_path: Path) -> None:
    model = torch.nn.Linear(8, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ckpt_1 = tmp_path / "step_1.pt"
    ckpt_2 = tmp_path / "step_2.pt"
    save_checkpoint(ckpt_1, model, optimizer, step=1)
    save_checkpoint(ckpt_2, model, optimizer, step=2)
    assert (tmp_path / "step_1.pt.sha256").exists()
    assert (tmp_path / "step_2.pt.sha256").exists()

    latest = latest_checkpoint_path(tmp_path)
    assert latest is not None
    assert latest.name == "latest.pt"
    resolved = resolve_resume_checkpoint("latest", save_dir=tmp_path)
    assert resolved == latest


def test_load_restores_training_state_and_rng(tmp_path: Path) -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = build_warmup_decay_scheduler(
        optimizer=optimizer,
        total_steps=10,
        warmup_steps=2,
        min_lr=1e-4,
        base_lr=1e-3,
    )
    assert scheduler is not None
    scaler = build_grad_scaler(device=torch.device("cpu"), precision="fp32")

    random.seed(42)
    torch.manual_seed(42)
    try:
        import numpy as np  # local optional
    except Exception:  # pragma: no cover
        np = None
    if np is not None:
        np.random.seed(42)

    py_state = random.getstate()
    torch_state = torch.get_rng_state()
    np_state = np.random.get_state() if np is not None else None

    ckpt = tmp_path / "step_3.pt"
    save_checkpoint(
        ckpt,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        step=3,
        extra={"unit": True},
    )

    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    optimizer.param_groups[0]["lr"] = 5e-4
    optimizer.step()
    scheduler.step()
    random.seed(777)
    torch.manual_seed(777)
    if np is not None:
        np.random.seed(777)

    payload = load_checkpoint(
        ckpt,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        restore_rng=True,
        validate_integrity=True,
    )
    assert int(payload["step"]) == 3
    assert payload["extra"]["unit"] is True

    assert random.getstate() == py_state
    assert torch.equal(torch.get_rng_state(), torch_state)
    if np is not None and np_state is not None:
        _assert_numpy_state_equal(np.random.get_state(), np_state)


def test_load_checkpoint_strict_integrity_fails_without_sidecar(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = tmp_path / "step_1.pt"
    save_checkpoint(ckpt, model, optimizer, step=1)
    (tmp_path / "step_1.pt.sha256").unlink()
    with pytest.raises(RuntimeError):
        load_checkpoint(ckpt, model=model, optimizer=optimizer, strict_integrity=True)
