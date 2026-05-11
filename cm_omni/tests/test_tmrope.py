"""Unit tests for TMRoPE-like encoding."""

from __future__ import annotations

import torch

from cm_omni.modeling.tmrope import MODALITY_AUDIO, MODALITY_TEXT, TMRoPE, TMRoPEConfig


def test_tmrope_shape_and_rotation() -> None:
    tmrope = TMRoPE(TMRoPEConfig(base=10000.0, temporal_scale=1.0))

    q = torch.randn(2, 4, 6, 16)
    k = torch.randn(2, 4, 6, 16)
    position_ids = torch.arange(6).unsqueeze(0).expand(2, -1)
    modality_ids = torch.full((2, 6), MODALITY_TEXT, dtype=torch.long)
    time_ids = torch.arange(6).unsqueeze(0).expand(2, -1)

    q_out, k_out = tmrope(q, k, position_ids, modality_ids, time_ids)
    assert q_out.shape == q.shape
    assert k_out.shape == k.shape
    assert not torch.allclose(q_out, q)


def test_tmrope_modality_scaling_changes_phase() -> None:
    tmrope = TMRoPE(TMRoPEConfig(base=10000.0, temporal_scale=1.0, modality_scales={MODALITY_AUDIO: 3.0}))

    position_ids = torch.tensor([[1, 2, 3]])
    text_mod = torch.full((1, 3), MODALITY_TEXT, dtype=torch.long)
    audio_mod = torch.full((1, 3), MODALITY_AUDIO, dtype=torch.long)
    time_ids = torch.tensor([[1, 2, 3]])

    text_cos, _ = tmrope.build_cos_sin(position_ids, text_mod, time_ids, head_dim=8)
    audio_cos, _ = tmrope.build_cos_sin(position_ids, audio_mod, time_ids, head_dim=8)

    assert not torch.allclose(text_cos, audio_cos)
