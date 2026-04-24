"""Tiny CPU shape/forward test for CM-Omni."""

from __future__ import annotations

import torch

from cm_omni.modeling.configuration_cm_omni import CMOmniConfig
from cm_omni.modeling.omni_model import CMOmniModel


def _tiny_config() -> CMOmniConfig:
    return CMOmniConfig.from_dict(
        {
            "vocab_size": 256,
            "speech_vocab_size": 64,
            "num_speech_codebooks": 4,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "ffw_multiplier": 2.0,
            "modality": {
                "image_input_dim": 32,
                "audio_input_dim": 16,
                "video_input_dim": 24,
                "audio_block_size": 4,
                "video_block_size": 2,
            },
        }
    )


def test_tiny_forward_shapes_cpu() -> None:
    cfg = _tiny_config()
    model = CMOmniModel(cfg)
    model.eval()

    text = torch.randint(0, cfg.vocab_size, (2, 8))
    image = torch.randn(2, 4, cfg.modality.image_input_dim)
    audio = torch.randn(2, 12, cfg.modality.audio_input_dim)
    video = torch.randn(2, 6, cfg.modality.video_input_dim)

    text_labels = text.clone()
    speech_labels = torch.randint(0, cfg.speech_vocab_size, (2, 8, cfg.num_speech_codebooks))

    with torch.no_grad():
        out = model(
            text_input_ids=text,
            image_inputs=image,
            audio_inputs=audio,
            video_inputs=video,
            text_labels=text_labels,
            speech_labels=speech_labels,
        )

    assert out.hidden_states.shape == (2, 18, cfg.d_model)
    assert out.text_logits.shape == (2, 18, cfg.vocab_size)
    assert out.speech_logits.shape == (2, 18, cfg.num_speech_codebooks, cfg.speech_vocab_size)
    assert out.loss is not None
