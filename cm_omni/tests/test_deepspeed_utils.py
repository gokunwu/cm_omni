"""DeepSpeed utility fallback tests."""

from __future__ import annotations

import torch

from cm_omni.training import deepspeed_utils


def test_initialize_deepspeed_fallback_on_init_error(monkeypatch) -> None:
    class _DummyDeepSpeed:
        @staticmethod
        def initialize(**kwargs):
            raise RuntimeError("batch mismatch")

    monkeypatch.setattr(deepspeed_utils, "deepspeed", _DummyDeepSpeed())
    monkeypatch.setattr(deepspeed_utils, "can_enable_deepspeed", lambda: True)
    monkeypatch.setattr(deepspeed_utils, "load_deepspeed_config", lambda path: {})

    model = torch.nn.Linear(8, 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    engine, opt = deepspeed_utils.initialize_deepspeed(
        model=model,
        optimizer=optimizer,
        model_parameters=model.parameters(),
        config_path="unused.json",
    )

    assert engine is None
    assert opt is optimizer
