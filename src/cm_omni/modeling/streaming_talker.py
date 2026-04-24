"""Streaming utilities for Talker decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from cm_omni.modeling.talker import TalkerModel


@dataclass
class StreamingStepOutput:
    """Output structure for a single streaming decoding step."""

    text_logits: Tensor
    speech_logits: Tensor


class StreamingTalkerDecoder:
    """Stateful step-by-step wrapper around :class:`TalkerModel`."""

    def __init__(self, talker: TalkerModel) -> None:
        self.talker = talker
        self.state: Optional[Tensor] = None

    def reset(self) -> None:
        """Clear recurrent state for a new stream."""
        self.state = None

    @torch.no_grad()
    def step(self, hidden_step: Tensor) -> StreamingStepOutput:
        """Decode one timestep.

        Args:
            hidden_step: [B, D] or [B, 1, D]
        """
        if hidden_step.ndim == 2:
            hidden_step = hidden_step.unsqueeze(1)
        if hidden_step.ndim != 3 or hidden_step.size(1) != 1:
            raise ValueError(f"Expected hidden step [B, D] or [B, 1, D], got {tuple(hidden_step.shape)}")

        out = self.talker(hidden_step, state=self.state)
        self.state = out.next_state

        return StreamingStepOutput(
            text_logits=out.text_logits[:, -1, :],
            speech_logits=out.speech_logits[:, -1, :, :],
        )

    @torch.no_grad()
    def decode_sequence(self, hidden_states: Tensor) -> tuple[Tensor, Tensor]:
        """Decode a whole sequence by repeated step calls."""
        self.reset()
        text_chunks = []
        speech_chunks = []
        for t in range(hidden_states.size(1)):
            step_out = self.step(hidden_states[:, t : t + 1, :])
            text_chunks.append(step_out.text_logits.unsqueeze(1))
            speech_chunks.append(step_out.speech_logits.unsqueeze(1))
        text_logits = torch.cat(text_chunks, dim=1)
        speech_logits = torch.cat(speech_chunks, dim=1)
        return text_logits, speech_logits
