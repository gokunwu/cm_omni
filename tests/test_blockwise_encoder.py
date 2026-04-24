"""Tests for block-wise pooling and encoder paths."""

from __future__ import annotations

import torch

from cm_omni.modeling.blockwise import blockwise_pool_1d
from cm_omni.modeling.encoders import AudioBlockEncoder, VideoBlockEncoder


def test_blockwise_pool_1d_shape() -> None:
    x = torch.randn(2, 10, 8)
    out = blockwise_pool_1d(x, block_size=4)
    assert out.shape == (2, 3, 8)


def test_audio_video_block_encoders() -> None:
    audio_encoder = AudioBlockEncoder(input_dim=16, d_model=32, block_size=4)
    video_encoder = VideoBlockEncoder(input_dim=24, d_model=32, block_size=2)

    audio = torch.randn(2, 9, 16)
    video = torch.randn(2, 5, 24)

    audio_out = audio_encoder(audio)
    video_out = video_encoder(video)

    assert audio_out.shape == (2, 3, 32)
    assert video_out.shape == (2, 3, 32)
