"""Raw media frontend tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cm_omni.data.media_frontends import (
    load_audio_feature_sequence,
    load_image_feature_sequence,
)


def test_image_frontend_outputs_expected_shape(tmp_path: Path) -> None:
    from PIL import Image

    image = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    image_path = tmp_path / "sample.png"
    Image.fromarray(image).save(image_path)

    features = load_image_feature_sequence(image_path, seq_len=5, feat_dim=32)
    assert features.shape == (5, 32)


def test_audio_frontend_outputs_expected_shape(tmp_path: Path) -> None:
    import soundfile as sf

    sample_rate = 24000
    t = torch.linspace(0, 1, sample_rate)
    waveform = torch.sin(2.0 * torch.pi * 440.0 * t).unsqueeze(0)
    audio_path = tmp_path / "sample.wav"
    sf.write(str(audio_path), waveform.squeeze(0).numpy(), samplerate=sample_rate)

    features = load_audio_feature_sequence(audio_path, seq_len=12, feat_dim=48)
    assert features.shape == (12, 48)
