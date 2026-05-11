"""Talker decoder heads for text and speech token generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from cm_omni.modeling.configuration_cm_omni import CMOmniConfig


@dataclass
class TalkerOutput:
    """Output container for Talker forward pass."""

    text_logits: Tensor
    speech_logits: Tensor
    loss: Optional[Tensor]
    text_loss: Optional[Tensor]
    speech_loss: Optional[Tensor]
    next_state: Optional[Tensor]


class TalkerModel(nn.Module):
    """Streaming-friendly Talker with text and speech output paths."""

    def __init__(self, config: CMOmniConfig) -> None:
        super().__init__()
        self.config = config
        self.rnn = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=config.talker_rnn_layers,
            batch_first=True,
            dropout=config.talker_dropout if config.talker_rnn_layers > 1 else 0.0,
        )

        self.text_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.speech_head = nn.Linear(
            config.d_model,
            config.speech_vocab_size * config.num_speech_codebooks,
            bias=False,
        )

    def _compute_text_loss(self, text_logits: Tensor, text_labels: Tensor) -> Tensor:
        return F.cross_entropy(
            text_logits.reshape(-1, text_logits.size(-1)),
            text_labels.reshape(-1),
            ignore_index=-100,
        )

    def _compute_speech_loss(self, speech_logits: Tensor, speech_labels: Tensor) -> Tensor:
        # speech_logits: [B, T, K, V], speech_labels: [B, T, K]
        losses = []
        codebooks = min(speech_logits.size(2), speech_labels.size(2))
        for codebook_idx in range(codebooks):
            logits = speech_logits[:, :, codebook_idx, :]
            labels = speech_labels[:, :, codebook_idx]
            if not torch.any(labels != -100):
                continue
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
            losses.append(loss)
        if not losses:
            return torch.zeros((), device=speech_logits.device, dtype=speech_logits.dtype)
        return torch.stack(losses).mean()

    def forward(
        self,
        hidden_states: Tensor,
        text_labels: Optional[Tensor] = None,
        speech_labels: Optional[Tensor] = None,
        state: Optional[Tensor] = None,
    ) -> TalkerOutput:
        talker_states, next_state = self.rnn(hidden_states, state)

        text_logits = self.text_head(hidden_states)
        speech_logits = self.speech_head(talker_states)
        speech_logits = speech_logits.view(
            hidden_states.size(0),
            hidden_states.size(1),
            self.config.num_speech_codebooks,
            self.config.speech_vocab_size,
        )

        text_loss: Optional[Tensor] = None
        speech_loss: Optional[Tensor] = None
        total_loss: Optional[Tensor] = None

        if text_labels is not None:
            text_loss = self._compute_text_loss(text_logits, text_labels)
            total_loss = text_loss if total_loss is None else total_loss + text_loss

        if speech_labels is not None:
            speech_loss = self._compute_speech_loss(speech_logits, speech_labels)
            total_loss = speech_loss if total_loss is None else total_loss + speech_loss

        return TalkerOutput(
            text_logits=text_logits,
            speech_logits=speech_logits,
            loss=total_loss,
            text_loss=text_loss,
            speech_loss=speech_loss,
            next_state=next_state,
        )
