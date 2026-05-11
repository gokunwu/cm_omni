"""Configuration utilities for CM-Omni models.

This module keeps configuration logic lightweight and explicit so training scripts can
load tiny CPU-debug configs or production-scale GPU configs from YAML files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class RopeScalingConfig:
    """Long-context RoPE scaling parameters."""

    enabled: bool = False
    factor: float = 1.0
    original_max_position_embeddings: int = 4096


@dataclass
class ModalityConfig:
    """Input dimensions and block settings for modalities."""

    image_input_dim: int = 1024
    audio_input_dim: int = 128
    video_input_dim: int = 512
    audio_block_size: int = 8
    video_block_size: int = 4


@dataclass
class CMOmniConfig:
    """Unified model configuration for Thinker-Talker style omni model."""

    vocab_size: int = 32000
    speech_vocab_size: int = 1024
    num_speech_codebooks: int = 8
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    d_model: int = 1024
    n_heads: int = 16
    n_layers: int = 24
    ffw_multiplier: float = 4.0
    dropout: float = 0.0
    max_position_embeddings: int = 4096

    rope_base: float = 10000.0
    tmrope_temporal_scale: float = 1.0
    tmrope_audio_scale: float = 2.0
    tmrope_video_scale: float = 1.5

    talker_rnn_layers: int = 1
    talker_dropout: float = 0.0

    modality: ModalityConfig = field(default_factory=ModalityConfig)
    rope_scaling: RopeScalingConfig = field(default_factory=RopeScalingConfig)

    tie_word_embeddings: bool = False
    gradient_checkpointing: bool = False
    attention_backend: str = "auto"

    @property
    def head_dim(self) -> int:
        """Return attention head dimension."""
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        return self.d_model // self.n_heads

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "CMOmniConfig":
        """Build config from a Python dictionary."""
        payload = dict(raw)

        modality_raw = payload.pop("modality", {})
        rope_scaling_raw = payload.pop("rope_scaling", {})
        valid_keys = {f.name for f in fields(cls)}
        payload = {k: v for k, v in payload.items() if k in valid_keys}

        config = cls(
            **payload,
            modality=ModalityConfig(**modality_raw),
            rope_scaling=RopeScalingConfig(**rope_scaling_raw),
        )
        _validate_config(config)
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CMOmniConfig":
        """Load config from a YAML file."""
        yaml_path = Path(path)
        with yaml_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise TypeError("YAML root must be a mapping.")
        if "model_config" in data:
            model_path_raw = Path(str(data["model_config"]))
            candidate_paths = []
            if model_path_raw.is_absolute():
                candidate_paths.append(model_path_raw)
            else:
                candidate_paths.append((Path.cwd() / model_path_raw).resolve())
                candidate_paths.append((yaml_path.parent / model_path_raw).resolve())

            model_path = next((p for p in candidate_paths if p.exists()), None)
            if model_path is None:
                tried = ", ".join(str(p) for p in candidate_paths)
                raise FileNotFoundError(f"model_config file not found. Tried: {tried}")
            with model_path.open("r", encoding="utf-8") as f:
                model_data = yaml.safe_load(f) or {}
            if not isinstance(model_data, dict):
                raise TypeError("model_config YAML root must be a mapping.")
            data = model_data
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize config into a dictionary."""
        return asdict(self)


def load_cm_omni_config(path: str | Path) -> CMOmniConfig:
    """Convenience loader used by training scripts."""
    return CMOmniConfig.from_yaml(path)


def _validate_config(config: CMOmniConfig) -> None:
    """Validate core invariants to fail fast during setup."""
    if config.vocab_size <= 0:
        raise ValueError("vocab_size must be > 0")
    if config.speech_vocab_size <= 0:
        raise ValueError("speech_vocab_size must be > 0")
    if config.num_speech_codebooks <= 0:
        raise ValueError("num_speech_codebooks must be > 0")
    if config.n_layers <= 0:
        raise ValueError("n_layers must be > 0")
    if config.n_heads <= 0:
        raise ValueError("n_heads must be > 0")
    if config.d_model <= 0:
        raise ValueError("d_model must be > 0")
    _ = config.head_dim
