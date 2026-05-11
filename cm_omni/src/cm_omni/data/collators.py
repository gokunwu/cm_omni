"""Batch collators for multimodal pretraining."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch import Tensor


def _pad_1d(sequences: List[Tensor], pad_value: int) -> Tensor:
    max_len = max(seq.size(0) for seq in sequences)
    out = torch.full((len(sequences), max_len), pad_value, dtype=sequences[0].dtype)
    for idx, seq in enumerate(sequences):
        out[idx, : seq.size(0)] = seq
    return out


def _pad_2d_sequence(sequences: List[Tensor], pad_value: float = 0.0) -> Tensor:
    max_len = max(seq.size(0) for seq in sequences)
    feat_dim = sequences[0].size(-1)
    out = torch.full((len(sequences), max_len, feat_dim), pad_value, dtype=sequences[0].dtype)
    for idx, seq in enumerate(sequences):
        out[idx, : seq.size(0), :] = seq
    return out


def _pad_3d_sequence(sequences: List[Tensor], pad_value: int = -100) -> Tensor:
    max_len = max(seq.size(0) for seq in sequences)
    codebooks = sequences[0].size(-1)
    out = torch.full((len(sequences), max_len, codebooks), pad_value, dtype=sequences[0].dtype)
    for idx, seq in enumerate(sequences):
        out[idx, : seq.size(0), :] = seq
    return out


@dataclass
class OmniBatchCollator:
    """Collate multimodal samples into padded mini-batches."""

    pad_token_id: int = 0
    speech_pad_value: int = -100

    def __call__(self, batch: List[Dict[str, Tensor]]) -> Dict[str, Optional[Tensor]]:
        text_ids = [item["text_input_ids"].long() for item in batch]
        text_input_ids = _pad_1d(text_ids, pad_value=self.pad_token_id)

        attention_mask = (text_input_ids != self.pad_token_id).long()

        text_labels = text_input_ids.clone()
        text_labels[text_labels == self.pad_token_id] = -100

        output: Dict[str, Optional[Tensor]] = {
            "text_input_ids": text_input_ids,
            "attention_mask": attention_mask,
            "text_labels": text_labels,
        }

        for key in ["image_inputs", "audio_inputs", "video_inputs"]:
            values = [item.get(key) for item in batch]
            if any(value is not None for value in values):
                template = next(value for value in values if value is not None)
                assert template is not None
                fixed: List[Tensor] = []
                for value in values:
                    if value is None:
                        fixed.append(torch.zeros((0, template.size(-1)), dtype=template.dtype))
                    else:
                        fixed.append(value)
                output[key] = _pad_2d_sequence(fixed, pad_value=0.0)
            else:
                output[key] = None

        hidden_values = [item.get("hidden_states") for item in batch]
        if any(value is not None for value in hidden_values):
            template = next(value for value in hidden_values if value is not None)
            assert template is not None
            fixed_hidden: List[Tensor] = []
            for value in hidden_values:
                if value is None:
                    fixed_hidden.append(torch.zeros((0, template.size(-1)), dtype=template.dtype))
                else:
                    fixed_hidden.append(value)
            output["hidden_states"] = _pad_2d_sequence(fixed_hidden, pad_value=0.0)
        else:
            output["hidden_states"] = None

        speech_values = [item.get("speech_labels") for item in batch]
        if any(value is not None for value in speech_values):
            template = next(value for value in speech_values if value is not None)
            assert template is not None
            fixed_speech: List[Tensor] = []
            for value in speech_values:
                if value is None:
                    fixed_speech.append(
                        torch.full((0, template.size(-1)), self.speech_pad_value, dtype=template.dtype)
                    )
                else:
                    fixed_speech.append(value)
            output["speech_labels"] = _pad_3d_sequence(fixed_speech, pad_value=self.speech_pad_value)
        else:
            output["speech_labels"] = None

        return output
