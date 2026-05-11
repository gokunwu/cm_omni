"""Core neural network layers for CM-Omni."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root-mean-square normalization used in modern LLM backbones."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.weight


class SwiGLUFeedForward(nn.Module):
    """SwiGLU MLP block with configurable expansion ratio."""

    def __init__(self, dim: int, multiplier: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * multiplier)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(dim, hidden, bias=False)
        self.w_out = nn.Linear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        gate = torch.nn.functional.silu(self.w1(x))
        value = self.w2(x)
        return self.w_out(self.dropout(gate * value))


class LearnedScalarGate(nn.Module):
    """A tiny residual gate helpful for stable multimodal fusion experiments."""

    def __init__(self, init: float = 1.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(init)))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale


def causal_mask(seq_len: int, device: torch.device) -> Tensor:
    """Build a standard lower-triangular causal attention mask."""
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)


def scaled_init_std(d_model: int, n_layers: int) -> float:
    """Return a conservative initialization std for residual projections."""
    return 1.0 / math.sqrt(2.0 * d_model * max(n_layers, 1))
