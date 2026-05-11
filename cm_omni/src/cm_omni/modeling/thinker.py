"""Thinker backbone for multimodal reasoning tokens."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from cm_omni.modeling.configuration_cm_omni import CMOmniConfig
from cm_omni.modeling.layers import RMSNorm, SwiGLUFeedForward
from cm_omni.modeling.rotary import apply_rope, build_rope_cos_sin
from cm_omni.modeling.tmrope import TMRoPE, TMRoPEConfig


@dataclass
class ThinkerOutput:
    """Container for Thinker hidden states."""

    hidden_states: Tensor


class MultiHeadSelfAttention(nn.Module):
    """Self-attention with optional TMRoPE."""

    def __init__(self, config: CMOmniConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.attention_backend = config.attention_backend.strip().lower()

        self.qkv = nn.Linear(config.d_model, config.d_model * 3, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.tmrope = TMRoPE(
            TMRoPEConfig(
                base=config.rope_base,
                temporal_scale=config.tmrope_temporal_scale,
                modality_scales={
                    2: config.tmrope_audio_scale,
                    3: config.tmrope_video_scale,
                },
            )
        )
        self.long_context_scale = config.rope_scaling.factor if config.rope_scaling.enabled else 1.0

    def _shape(self, x: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        x = x.view(bsz, seq_len, self.n_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def _apply_position_encoding(
        self,
        q: Tensor,
        k: Tensor,
        position_ids: Tensor,
        modality_ids: Optional[Tensor],
        time_ids: Optional[Tensor],
    ) -> tuple[Tensor, Tensor]:
        if modality_ids is not None and time_ids is not None:
            return self.tmrope(q, k, position_ids, modality_ids, time_ids)

        cos, sin = build_rope_cos_sin(
            position_ids=position_ids,
            dim=self.head_dim,
            base=self.tmrope.config.base,
            scale=self.long_context_scale,
        )
        cos = cos.to(dtype=q.dtype)
        sin = sin.to(dtype=q.dtype)
        return apply_rope(q, k, cos, sin)

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor,
        modality_ids: Optional[Tensor] = None,
        time_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        is_causal: bool = True,
    ) -> Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, chunks=3, dim=-1)

        q = self._shape(q)
        k = self._shape(k)
        v = self._shape(v)

        q, k = self._apply_position_encoding(q, k, position_ids, modality_ids, time_ids)

        attn_mask: Optional[Tensor] = None
        if attention_mask is not None:
            if attention_mask.ndim != 2:
                raise ValueError(f"Expected attention_mask [B, T], got {tuple(attention_mask.shape)}")
            key_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
            attn_mask = key_mask.expand(bsz, 1, seq_len, seq_len)

        sdp_ctx = nullcontext()
        if q.device.type == "cuda" and hasattr(torch.backends.cuda, "sdp_kernel"):
            if self.attention_backend == "flash":
                sdp_ctx = torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False)
            elif self.attention_backend in {"mem_efficient", "efficient"}:
                sdp_ctx = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True)
            elif self.attention_backend == "math":
                sdp_ctx = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
        with sdp_ctx:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal and attn_mask is None,
            )

        out = out.permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.out_proj(out)


class ThinkerBlock(nn.Module):
    """Transformer decoder block for the Thinker."""

    def __init__(self, config: CMOmniConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = MultiHeadSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = SwiGLUFeedForward(config.d_model, config.ffw_multiplier, config.dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor,
        modality_ids: Optional[Tensor] = None,
        time_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        is_causal: bool = True,
    ) -> Tensor:
        x = x + self.dropout(
            self.attn(
                self.norm1(x),
                position_ids=position_ids,
                modality_ids=modality_ids,
                time_ids=time_ids,
                attention_mask=attention_mask,
                is_causal=is_causal,
            )
        )
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class ThinkerModel(nn.Module):
    """Stacked Thinker transformer blocks."""

    def __init__(self, config: CMOmniConfig) -> None:
        super().__init__()
        self.gradient_checkpointing = bool(config.gradient_checkpointing)
        self.layers = nn.ModuleList([ThinkerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)

    def _forward_layer(
        self,
        layer: ThinkerBlock,
        hidden: Tensor,
        position_ids: Tensor,
        modality_ids: Optional[Tensor],
        time_ids: Optional[Tensor],
        attention_mask: Optional[Tensor],
        is_causal: bool,
    ) -> Tensor:
        return layer(
            hidden,
            position_ids=position_ids,
            modality_ids=modality_ids,
            time_ids=time_ids,
            attention_mask=attention_mask,
            is_causal=is_causal,
        )

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor,
        modality_ids: Optional[Tensor] = None,
        time_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        is_causal: bool = True,
    ) -> ThinkerOutput:
        hidden = x
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                def _checkpointed_forward(h: Tensor, _layer: ThinkerBlock = layer) -> Tensor:
                    return self._forward_layer(
                        _layer,
                        h,
                        position_ids=position_ids,
                        modality_ids=modality_ids,
                        time_ids=time_ids,
                        attention_mask=attention_mask,
                        is_causal=is_causal,
                    )

                hidden = checkpoint(
                    _checkpointed_forward,
                    hidden,
                    use_reentrant=False,
                )
            else:
                hidden = self._forward_layer(
                    layer,
                    hidden,
                    position_ids=position_ids,
                    modality_ids=modality_ids,
                    time_ids=time_ids,
                    attention_mask=attention_mask,
                    is_causal=is_causal,
                )
        hidden = self.final_norm(hidden)
        return ThinkerOutput(hidden_states=hidden)
