"""RoPE helper functions."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor


def rotate_half(x: Tensor) -> Tensor:
    """Rotate the last dimension by half for RoPE."""
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    out = torch.stack((-x_odd, x_even), dim=-1)
    return out.flatten(start_dim=-2)


def build_inv_freq(dim: int, base: float, device: torch.device) -> Tensor:
    """Build inverse frequencies for RoPE."""
    if dim % 2 != 0:
        raise ValueError(f"RoPE dimension must be even, got {dim}")
    half_dim = dim // 2
    exponent = torch.arange(half_dim, device=device, dtype=torch.float32) / half_dim
    return 1.0 / (base ** exponent)


def build_rope_cos_sin(
    position_ids: Tensor,
    dim: int,
    base: float = 10000.0,
    scale: float = 1.0,
) -> Tuple[Tensor, Tensor]:
    """Build cosine/sine cache from explicit position IDs.

    Args:
        position_ids: [B, T] integer or float position values.
        dim: head dimension.
        base: RoPE base theta.
        scale: Optional scaling factor for long-context extension.

    Returns:
        cos, sin with shape [B, 1, T, dim].
    """
    device = position_ids.device
    inv_freq = build_inv_freq(dim, base, device)
    pos = position_ids.to(torch.float32) * float(scale)
    angles = pos.unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)
    angles = torch.repeat_interleave(angles, repeats=2, dim=-1)
    cos = torch.cos(angles).unsqueeze(1)
    sin = torch.sin(angles).unsqueeze(1)
    return cos, sin


def apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> Tuple[Tensor, Tensor]:
    """Apply precomputed RoPE cosine/sine to Q/K tensors."""
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot
