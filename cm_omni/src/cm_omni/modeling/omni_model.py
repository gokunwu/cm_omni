"""Top-level CM-Omni model: encoders + Thinker + Talker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn

from cm_omni.modeling.configuration_cm_omni import CMOmniConfig
from cm_omni.modeling.encoders import OmniInputEncoders
from cm_omni.modeling.talker import TalkerModel
from cm_omni.modeling.thinker import ThinkerModel
from cm_omni.modeling.tmrope import build_modal_position_tensors


@dataclass
class CMOmniOutput:
    """Output structure for CM-Omni forward."""

    hidden_states: Tensor
    text_logits: Tensor
    speech_logits: Tensor
    loss: Optional[Tensor]
    text_loss: Optional[Tensor]
    speech_loss: Optional[Tensor]
    loss_dict: Dict[str, float]
    position_ids: Tensor
    modality_ids: Tensor
    time_ids: Tensor


class CMOmniModel(nn.Module):
    """Thinker-Talker multimodal base model from random initialization."""

    def __init__(self, config: CMOmniConfig) -> None:
        super().__init__()
        self.config = config
        self.encoders = OmniInputEncoders(config)
        self.thinker = ThinkerModel(config)
        self.talker = TalkerModel(config)

        if config.tie_word_embeddings:
            self.talker.text_head.weight = self.encoders.text.embedding.weight

    def _concat_modalities(
        self,
        text_emb: Tensor,
        image_emb: Optional[Tensor],
        audio_emb: Optional[Tensor],
        video_emb: Optional[Tensor],
    ) -> tuple[Tensor, int, int, int, int]:
        segs = [text_emb]
        text_len = text_emb.size(1)

        image_len = 0
        audio_len = 0
        video_len = 0

        if image_emb is not None:
            segs.append(image_emb)
            image_len = image_emb.size(1)
        if audio_emb is not None:
            segs.append(audio_emb)
            audio_len = audio_emb.size(1)
        if video_emb is not None:
            segs.append(video_emb)
            video_len = video_emb.size(1)

        return torch.cat(segs, dim=1), text_len, image_len, audio_len, video_len

    @staticmethod
    def _expand_text_labels(text_labels: Optional[Tensor], total_len: int, device: torch.device) -> Optional[Tensor]:
        if text_labels is None:
            return None
        if text_labels.size(1) == total_len:
            return text_labels

        out = torch.full((text_labels.size(0), total_len), -100, device=device, dtype=text_labels.dtype)
        out[:, : text_labels.size(1)] = text_labels
        return out

    @staticmethod
    def _expand_speech_labels(
        speech_labels: Optional[Tensor], total_len: int, num_codebooks: int, device: torch.device
    ) -> Optional[Tensor]:
        if speech_labels is None:
            return None
        if speech_labels.ndim != 3:
            raise ValueError(f"speech_labels must be [B, T, K], got {tuple(speech_labels.shape)}")
        if speech_labels.size(1) == total_len:
            return speech_labels

        out = torch.full(
            (speech_labels.size(0), total_len, num_codebooks),
            -100,
            device=device,
            dtype=speech_labels.dtype,
        )
        out[:, : speech_labels.size(1), :] = speech_labels
        return out

    def forward(
        self,
        text_input_ids: Tensor,
        image_inputs: Optional[Tensor] = None,
        audio_inputs: Optional[Tensor] = None,
        video_inputs: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        text_labels: Optional[Tensor] = None,
        speech_labels: Optional[Tensor] = None,
    ) -> CMOmniOutput:
        text_emb = self.encoders.encode_text(text_input_ids)
        image_emb = self.encoders.encode_image(image_inputs)
        audio_emb = self.encoders.encode_audio(audio_inputs)
        video_emb = self.encoders.encode_video(video_inputs)

        fused, text_len, image_len, audio_len, video_len = self._concat_modalities(
            text_emb=text_emb,
            image_emb=image_emb,
            audio_emb=audio_emb,
            video_emb=video_emb,
        )

        batch_size = fused.size(0)
        position_ids, modality_ids, time_ids = build_modal_position_tensors(
            text_len=text_len,
            image_len=image_len,
            audio_len=audio_len,
            video_len=video_len,
            batch_size=batch_size,
            device=fused.device,
        )

        full_attention_mask = None
        if attention_mask is not None:
            if attention_mask.size(1) != text_len:
                raise ValueError("attention_mask length must match text length")
            chunks = [attention_mask]
            if image_len > 0:
                chunks.append(torch.ones((batch_size, image_len), device=fused.device, dtype=attention_mask.dtype))
            if audio_len > 0:
                chunks.append(torch.ones((batch_size, audio_len), device=fused.device, dtype=attention_mask.dtype))
            if video_len > 0:
                chunks.append(torch.ones((batch_size, video_len), device=fused.device, dtype=attention_mask.dtype))
            full_attention_mask = torch.cat(chunks, dim=1)

        thinker_out = self.thinker(
            fused,
            position_ids=position_ids,
            modality_ids=modality_ids,
            time_ids=time_ids,
            attention_mask=full_attention_mask,
            is_causal=True,
        )

        total_len = thinker_out.hidden_states.size(1)
        expanded_text_labels = self._expand_text_labels(text_labels, total_len, fused.device)
        expanded_speech_labels = self._expand_speech_labels(
            speech_labels,
            total_len,
            self.config.num_speech_codebooks,
            fused.device,
        )

        talker_out = self.talker(
            thinker_out.hidden_states,
            text_labels=expanded_text_labels,
            speech_labels=expanded_speech_labels,
        )

        loss_dict: Dict[str, float] = {}
        if talker_out.text_loss is not None:
            loss_dict["text_loss"] = float(talker_out.text_loss.detach().cpu())
        if talker_out.speech_loss is not None:
            loss_dict["speech_loss"] = float(talker_out.speech_loss.detach().cpu())
        if talker_out.loss is not None:
            loss_dict["total_loss"] = float(talker_out.loss.detach().cpu())

        return CMOmniOutput(
            hidden_states=thinker_out.hidden_states,
            text_logits=talker_out.text_logits,
            speech_logits=talker_out.speech_logits,
            loss=talker_out.loss,
            text_loss=talker_out.text_loss,
            speech_loss=talker_out.speech_loss,
            loss_dict=loss_dict,
            position_ids=position_ids,
            modality_ids=modality_ids,
            time_ids=time_ids,
        )
