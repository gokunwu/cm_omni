"""TMRoPE-like positional encoding for multimodal temporal alignment.

The implementation is intentionally lightweight and testable on CPU.
It extends RoPE by modulating token phase using modality-dependent temporal scales.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import Tensor

from cm_omni.modeling.rotary import apply_rope, build_inv_freq

MODALITY_TEXT = 0
MODALITY_IMAGE = 1
MODALITY_AUDIO = 2
MODALITY_VIDEO = 3


@dataclass
class TMRoPEConfig:
    """Runtime parameters for TMRoPE."""

    base: float = 10000.0
    temporal_scale: float = 1.0
    modality_scales: Dict[int, float] | None = None

    def resolved_modality_scales(self) -> Dict[int, float]:
        """Return modality scale map with defaults."""
        defaults = {
            MODALITY_TEXT: 1.0,
            MODALITY_IMAGE: 1.0,
            MODALITY_AUDIO: 2.0,
            MODALITY_VIDEO: 1.5,
        }
        if self.modality_scales is None:
            return defaults
        merged = dict(defaults)
        merged.update(self.modality_scales)
        return merged


class TMRoPE:
    """Apply TMRoPE-like rotation to Q/K tensors."""

    def __init__(self, config: TMRoPEConfig) -> None:
        self.config = config

    def _phase(
        self,
        position_ids: Tensor,
        modality_ids: Tensor,
        time_ids: Tensor,
    ) -> Tensor:
        scales = self.config.resolved_modality_scales()
        phase_scale = torch.ones_like(position_ids, dtype=torch.float32)
        for modality_id, value in scales.items():
            phase_scale = torch.where(modality_ids == modality_id, torch.tensor(float(value), device=position_ids.device), phase_scale)
        return position_ids.to(torch.float32) + (time_ids.to(torch.float32) * phase_scale * self.config.temporal_scale)

    def build_cos_sin(
        self,
        position_ids: Tensor,
        modality_ids: Tensor,
        time_ids: Tensor,
        head_dim: int,
    ) -> Tuple[Tensor, Tensor]:
        """Build TMRoPE cosine/sine tensors.

        Returns tensors with shape [B, 1, T, head_dim].
        """
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        phase = self._phase(position_ids, modality_ids, time_ids)
        inv_freq = build_inv_freq(head_dim, self.config.base, position_ids.device)
        angles = phase.unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)
        angles = torch.repeat_interleave(angles, repeats=2, dim=-1)
        cos = torch.cos(angles).unsqueeze(1)
        sin = torch.sin(angles).unsqueeze(1)
        return cos.to(dtype=torch.float32), sin.to(dtype=torch.float32)

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        position_ids: Tensor,
        modality_ids: Tensor,
        time_ids: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Rotate Q/K using TMRoPE-like phase composition."""
        cos, sin = self.build_cos_sin(position_ids, modality_ids, time_ids, q.shape[-1])
        cos = cos.to(dtype=q.dtype)
        sin = sin.to(dtype=q.dtype)
        return apply_rope(q, k, cos, sin)


def build_modal_position_tensors(
    text_len: int,
    image_len: int,
    audio_len: int,
    video_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Create position/modality/time IDs for concatenated multimodal sequences."""
    total = text_len + image_len + audio_len + video_len
    position_ids = torch.arange(total, device=device).unsqueeze(0).expand(batch_size, -1)

    modality_segments = [
        torch.full((text_len,), MODALITY_TEXT, device=device, dtype=torch.long),
        torch.full((image_len,), MODALITY_IMAGE, device=device, dtype=torch.long),
        torch.full((audio_len,), MODALITY_AUDIO, device=device, dtype=torch.long),
        torch.full((video_len,), MODALITY_VIDEO, device=device, dtype=torch.long),
    ]
    modality_ids = torch.cat(modality_segments, dim=0).unsqueeze(0).expand(batch_size, -1)

    text_time = torch.arange(text_len, device=device)
    image_time = torch.arange(image_len, device=device)
    audio_time = torch.arange(audio_len, device=device)
    video_time = torch.arange(video_len, device=device)
    time_ids = torch.cat([text_time, image_time, audio_time, video_time], dim=0).unsqueeze(0).expand(batch_size, -1)

    return position_ids, modality_ids, time_ids
