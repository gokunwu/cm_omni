"""Block-wise utilities for audio/video encoder paths."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

PoolMode = Literal["mean", "max"]


def _pad_to_multiple(x: Tensor, multiple: int, value: float = 0.0) -> Tensor:
    """Pad sequence length to a multiple of `multiple` along dim=1."""
    if multiple <= 0:
        raise ValueError("multiple must be > 0")
    seq_len = x.size(1)
    remainder = seq_len % multiple
    if remainder == 0:
        return x
    pad_len = multiple - remainder
    pad_shape = list(x.shape)
    pad_shape[1] = pad_len
    pad_tensor = torch.full(pad_shape, value, dtype=x.dtype, device=x.device)
    return torch.cat([x, pad_tensor], dim=1)


def blockwise_pool_1d(x: Tensor, block_size: int, mode: PoolMode = "mean") -> Tensor:
    """Pool 1D sequence features in non-overlapping blocks.

    Args:
        x: [B, T, C]
    """
    if x.ndim != 3:
        raise ValueError(f"Expected [B, T, C], got {tuple(x.shape)}")
    x = _pad_to_multiple(x, block_size)
    bsz, seq_len, channels = x.shape
    x = x.view(bsz, seq_len // block_size, block_size, channels)
    if mode == "mean":
        return x.mean(dim=2)
    if mode == "max":
        return x.max(dim=2).values
    raise ValueError(f"Unsupported mode: {mode}")


def blockwise_pool_2d(x: Tensor, block_h: int, block_w: int, mode: PoolMode = "mean") -> Tensor:
    """Pool 2D feature maps into blocks.

    Args:
        x: [B, H, W, C]

    Returns:
        [B, N_blocks, C]
    """
    if x.ndim != 4:
        raise ValueError(f"Expected [B, H, W, C], got {tuple(x.shape)}")

    bsz, h, w, channels = x.shape
    if h % block_h != 0 or w % block_w != 0:
        new_h = ((h + block_h - 1) // block_h) * block_h
        new_w = ((w + block_w - 1) // block_w) * block_w
        pad = torch.zeros((bsz, new_h, new_w, channels), dtype=x.dtype, device=x.device)
        pad[:, :h, :w, :] = x
        x = pad
        h, w = new_h, new_w

    x = x.view(bsz, h // block_h, block_h, w // block_w, block_w, channels)
    if mode == "mean":
        x = x.mean(dim=2).mean(dim=3)
    elif mode == "max":
        x = x.max(dim=2).values.max(dim=3).values
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return x.reshape(bsz, -1, channels)


class BlockwiseProject(nn.Module):
    """Pool 1D blocks then project to model dimension."""

    def __init__(self, input_dim: int, output_dim: int, block_size: int, mode: PoolMode = "mean") -> None:
        super().__init__()
        self.block_size = block_size
        self.mode = mode
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        pooled = blockwise_pool_1d(x, block_size=self.block_size, mode=self.mode)
        return self.proj(pooled)
