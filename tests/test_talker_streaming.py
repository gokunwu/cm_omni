"""Streaming Talker consistency tests."""

from __future__ import annotations

import torch

from cm_omni.modeling.configuration_cm_omni import CMOmniConfig
from cm_omni.modeling.streaming_talker import StreamingTalkerDecoder
from cm_omni.modeling.talker import TalkerModel


def test_streaming_matches_full_decode() -> None:
    cfg = CMOmniConfig.from_dict(
        {
            "vocab_size": 128,
            "speech_vocab_size": 32,
            "num_speech_codebooks": 2,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
        }
    )
    talker = TalkerModel(cfg)
    talker.eval()

    hidden = torch.randn(2, 7, cfg.d_model)

    with torch.no_grad():
        full = talker(hidden)

    streamer = StreamingTalkerDecoder(talker)
    with torch.no_grad():
        text_stream, speech_stream = streamer.decode_sequence(hidden)

    assert torch.allclose(full.text_logits, text_stream, atol=1e-6)
    assert torch.allclose(full.speech_logits, speech_stream, atol=1e-6)
