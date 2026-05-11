"""Speech codec tokenizer interfaces.

This file defines a pluggable interface so production deployments can swap in a
real neural codec (e.g. EnCodec/SoundStream-style RVQ) without changing training code.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import torch
from torch import Tensor


@dataclass
class SpeechCodecConfig:
    """Configuration for speech tokenizer codec."""

    codebook_size: int = 1024
    num_codebooks: int = 8
    frame_stride: int = 320
    sample_rate: int = 24000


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


class HFEncodecCodec:
    """Neural codec wrapper based on local HuggingFace Encodec checkpoints."""

    def __init__(
        self,
        model_path: str | Path,
        config: SpeechCodecConfig,
        bandwidth: float = 6.0,
        device: str = "cpu",
    ) -> None:
        try:
            from transformers import EncodecModel  # type: ignore
        except Exception as exc:
            raise RuntimeError("transformers with EncodecModel support is required") from exc

        source = Path(model_path)
        if not source.exists():
            raise FileNotFoundError(f"Encodec model path not found: {source}")
        self.config = config
        self.bandwidth = float(bandwidth)
        self.device = torch.device(device)
        self.model = EncodecModel.from_pretrained(
            str(source),
            local_files_only=True,
            trust_remote_code=False,
        ).to(self.device)
        self.model.eval()

    def encode(self, waveform: Tensor) -> Tensor:
        if waveform.ndim == 2:
            wave = waveform.unsqueeze(1)
        elif waveform.ndim == 3:
            wave = waveform
        else:
            raise ValueError(f"Expected waveform [B, T] or [B, C, T], got {tuple(waveform.shape)}")

        if wave.size(1) > 2:
            raise ValueError(f"Encodec expects mono/stereo audio, got channels={wave.size(1)}")
        with torch.no_grad():
            output = self.model.encode(
                input_values=wave.to(self.device, dtype=torch.float32),
                bandwidth=self.bandwidth,
                return_dict=True,
            )
        codes = output.audio_codes
        if codes is None:
            raise RuntimeError("Encodec returned no audio codes")
        if codes.ndim != 4:
            raise RuntimeError(f"Unexpected Encodec code shape: {tuple(codes.shape)}")

        # [N_chunk, B, K, T_chunk] -> [B, N_chunk * T_chunk, K]
        packed = codes.permute(1, 0, 3, 2).contiguous()
        bsz, n_chunk, chunk_len, num_codebooks = packed.shape
        packed = packed.view(bsz, n_chunk * chunk_len, num_codebooks)
        return packed.to(torch.long).cpu()

    def decode(self, tokens: Tensor) -> Tensor:
        # Decode is only used for debugging in this repo. Keep a deterministic fallback.
        if tokens.ndim != 3:
            raise ValueError(f"Expected tokens [B, N, K], got {tuple(tokens.shape)}")
        bsz, n_frame, _ = tokens.shape
        value = tokens.to(torch.float32).mean(dim=-1) / max(self.config.codebook_size - 1, 1)
        value = (value * 2.0) - 1.0
        waveform = value.repeat_interleave(self.config.frame_stride, dim=-1)
        return waveform.reshape(bsz, n_frame * self.config.frame_stride)


def build_speech_codec(
    backend: str,
    *,
    model_path: str | Path = "",
    config: SpeechCodecConfig | None = None,
    bandwidth: float = 6.0,
    device: str = "cpu",
    strict: bool = False,
) -> Optional[SpeechCodecTokenizer]:
    """Construct speech codec backend by name.

    Supported backends:
    - "dummy": deterministic placeholder codec
    - "hf_encodec": neural codec loaded from local HF Encodec checkpoint directory
    """
    normalized = backend.strip().lower()
    cfg = config or SpeechCodecConfig()

    if not normalized:
        if strict:
            raise RuntimeError("Speech codec backend is required in strict mode")
        return None

    if normalized == "dummy":
        return DummyRVQCodec(cfg)

    if normalized == "hf_encodec":
        if not model_path:
            if strict:
                raise RuntimeError("hf_encodec backend requires non-empty speech_codec_path")
            warnings.warn("hf_encodec backend requested but speech_codec_path is empty", stacklevel=2)
            return None
        try:
            return HFEncodecCodec(
                model_path=model_path,
                config=cfg,
                bandwidth=bandwidth,
                device=device,
            )
        except Exception:
            if strict:
                raise
            warnings.warn(
                "Failed to initialize hf_encodec backend; falling back to no codec in non-strict mode",
                stacklevel=2,
            )
            return None

    if strict:
        raise RuntimeError(f"Unsupported speech codec backend in strict mode: {backend}")
    warnings.warn(f"Unsupported speech codec backend: {backend}", stacklevel=2)
    return None
