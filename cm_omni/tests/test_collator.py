"""Batch collator tests."""

from __future__ import annotations

import torch

from cm_omni.data.collators import OmniBatchCollator


def test_omni_collator_padding_and_modalities() -> None:
    collator = OmniBatchCollator(pad_token_id=0)

    batch = [
        {
            "text_input_ids": torch.tensor([1, 2, 3, 4]),
            "image_inputs": torch.randn(2, 8),
            "audio_inputs": torch.randn(3, 6),
            "speech_labels": torch.randint(0, 10, (4, 2)),
        },
        {
            "text_input_ids": torch.tensor([1, 2]),
            "image_inputs": torch.randn(1, 8),
            "audio_inputs": torch.randn(5, 6),
            "speech_labels": torch.randint(0, 10, (2, 2)),
        },
    ]

    out = collator(batch)

    assert out["text_input_ids"] is not None
    assert out["text_input_ids"].shape == (2, 4)
    assert out["attention_mask"] is not None
    assert out["attention_mask"].shape == (2, 4)

    assert out["image_inputs"] is not None
    assert out["image_inputs"].shape == (2, 2, 8)
    assert out["audio_inputs"] is not None
    assert out["audio_inputs"].shape == (2, 5, 6)

    assert out["speech_labels"] is not None
    assert out["speech_labels"].shape == (2, 4, 2)
    assert int(out["speech_labels"][1, 3, 0].item()) == -100
