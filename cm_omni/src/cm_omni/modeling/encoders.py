"""Input encoders for text/image/audio/video modalities."""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn

from cm_omni.modeling.blockwise import BlockwiseProject
from cm_omni.modeling.configuration_cm_omni import CMOmniConfig


class TextTokenEncoder(nn.Module):
    """Token embedding encoder for text input IDs."""

    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.dropout(self.embedding(input_ids))


class ImagePatchEncoder(nn.Module):
    """Project image patch features to model hidden size."""

    def __init__(self, input_dim: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, patches: Tensor) -> Tensor:
        if patches.ndim != 3:
            raise ValueError(f"Expected [B, N_patch, C], got {tuple(patches.shape)}")
        return self.dropout(self.proj(self.norm(patches)))


class AudioBlockEncoder(nn.Module):
    """Block-wise audio encoder for frame-level features."""

    def __init__(self, input_dim: int, d_model: int, block_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.projector = BlockwiseProject(input_dim=input_dim, output_dim=d_model, block_size=block_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, audio_frames: Tensor) -> Tensor:
        if audio_frames.ndim != 3:
            raise ValueError(f"Expected [B, T_audio, C], got {tuple(audio_frames.shape)}")
        return self.dropout(self.projector(audio_frames))


class VideoBlockEncoder(nn.Module):
    """Block-wise video encoder over temporal axis.

    Accepts either:
    - [B, T, C] pre-extracted frame embeddings.
    - [B, T, H, W, C] patch embeddings, internally averaged over spatial dims.
    """

    def __init__(self, input_dim: int, d_model: int, block_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.projector = BlockwiseProject(input_dim=input_dim, output_dim=d_model, block_size=block_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, video_frames: Tensor) -> Tensor:
        if video_frames.ndim == 5:
            video_frames = video_frames.mean(dim=2).mean(dim=2)
        if video_frames.ndim != 3:
            raise ValueError(
                "Expected [B, T_video, C] or [B, T_video, H, W, C], "
                f"got {tuple(video_frames.shape)}"
            )
        return self.dropout(self.projector(video_frames))


class OmniInputEncoders(nn.Module):
    """Container for all modality-specific encoders."""

    def __init__(self, config: CMOmniConfig) -> None:
        super().__init__()
        modality = config.modality
        self.text = TextTokenEncoder(config.vocab_size, config.d_model, config.dropout)
        self.image = ImagePatchEncoder(modality.image_input_dim, config.d_model, config.dropout)
        self.audio = AudioBlockEncoder(
            input_dim=modality.audio_input_dim,
            d_model=config.d_model,
            block_size=modality.audio_block_size,
            dropout=config.dropout,
        )
        self.video = VideoBlockEncoder(
            input_dim=modality.video_input_dim,
            d_model=config.d_model,
            block_size=modality.video_block_size,
            dropout=config.dropout,
        )

    def encode_text(self, input_ids: Tensor) -> Tensor:
        """Encode text tokens."""
        return self.text(input_ids)

    def encode_image(self, image_inputs: Optional[Tensor]) -> Optional[Tensor]:
        """Encode image patches if provided."""
        if image_inputs is None:
            return None
        return self.image(image_inputs)

    def encode_audio(self, audio_inputs: Optional[Tensor]) -> Optional[Tensor]:
        """Encode audio frames if provided."""
        if audio_inputs is None:
            return None
        return self.audio(audio_inputs)

    def encode_video(self, video_inputs: Optional[Tensor]) -> Optional[Tensor]:
        """Encode video frames if provided."""
        if video_inputs is None:
            return None
        return self.video(video_inputs)
