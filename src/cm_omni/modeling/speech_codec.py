"""Speech codec tokenizer interfaces.

This file defines a pluggable interface so production deployments can swap in a
real neural codec (e.g. EnCodec/SoundStream-style RVQ) without changing training code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor


@dataclass
class SpeechCodecConfig:
    """Configuration for speech tokenizer codec."""

    codebook_size: int = 1024
    num_codebooks: int = 8
    frame_stride: int = 320


class SpeechCodecTokenizer(Protocol):
    """Protocol for RVQ-like speech tokenizer implementations."""

    def encode(self, waveform: Tensor) -> Tensor:
        """Encode waveform [B, T] -> discrete tokens [B, N_frame, K]."""

    def decode(self, tokens: Tensor) -> Tensor:
        """Decode discrete tokens [B, N_frame, K] -> waveform [B, T]."""


class DummyRVQCodec:
    """A deterministic CPU-friendly RVQ placeholder.

    This class is intentionally simple and non-neural. It enables unit tests and pipeline
    wiring validation on machines without GPU or heavy codec dependencies.
    """

    def __init__(self, config: SpeechCodecConfig) -> None:
        self.config = config

    def encode(self, waveform: Tensor) -> Tensor:
        if waveform.ndim != 2:
            raise ValueError(f"Expected waveform [B, T], got {tuple(waveform.shape)}")

        bsz, total = waveform.shape
        stride = self.config.frame_stride
        num_frames = max(total // stride, 1)
        trimmed = waveform[:, : num_frames * stride]
        if trimmed.numel() == 0:
            trimmed = torch.zeros((bsz, stride), device=waveform.device, dtype=waveform.dtype)
            num_frames = 1

        frames = trimmed.view(bsz, num_frames, stride)
        frame_stat = frames.mean(dim=-1)

        tokens = []
        for codebook_id in range(self.config.num_codebooks):
            shifted = frame_stat + (codebook_id * 0.1)
            normalized = torch.sigmoid(shifted)
            token = (normalized * (self.config.codebook_size - 1)).long()
            tokens.append(token)

        return torch.stack(tokens, dim=-1)

    def decode(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 3:
            raise ValueError(f"Expected tokens [B, N, K], got {tuple(tokens.shape)}")

        bsz, num_frames, _ = tokens.shape
        value = tokens.to(torch.float32).mean(dim=-1) / max(self.config.codebook_size - 1, 1)
        value = (value * 2.0) - 1.0
        waveform = value.repeat_interleave(self.config.frame_stride, dim=-1)
        return waveform.reshape(bsz, num_frames * self.config.frame_stride)
