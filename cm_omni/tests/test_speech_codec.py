"""Speech codec backend tests."""

from __future__ import annotations

import pytest
import torch

from cm_omni.modeling.speech_codec import DummyRVQCodec, SpeechCodecConfig, build_speech_codec


def test_dummy_codec_encode_shape() -> None:
    codec = DummyRVQCodec(SpeechCodecConfig(codebook_size=64, num_codebooks=4, frame_stride=16))
    waveform = torch.randn(2, 160)
    tokens = codec.encode(waveform)
    assert tokens.ndim == 3
    assert tokens.shape[0] == 2
    assert tokens.shape[2] == 4


def test_build_codec_strict_requires_backend() -> None:
    with pytest.raises(RuntimeError, match="backend is required"):
        build_speech_codec("", strict=True)


def test_build_hf_encodec_strict_requires_path() -> None:
    with pytest.raises(RuntimeError, match="speech_codec_path"):
        build_speech_codec("hf_encodec", strict=True)
