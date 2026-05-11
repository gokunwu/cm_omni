"""Data pipeline integration tests for stage training entrypoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cm_omni.modeling.configuration_cm_omni import load_cm_omni_config
from cm_omni.training.data_pipeline import StageBatchConfig, build_stage_dataloader, resolve_stage_data_paths
from cm_omni.training.stage_config import load_stage_config

CONFIG_DIR = Path("configs")


def test_stage1_dataloader_builds_from_minimal_dataset_fallback(monkeypatch) -> None:
    monkeypatch.setenv("CM_OMNI_MINIMAL_DATA_FALLBACK", "1")
    stage_cfg = load_stage_config(CONFIG_DIR / "model_tiny_debug.yaml", default_stage="text_pretrain")
    model_cfg = load_cm_omni_config(CONFIG_DIR / "model_tiny_debug.yaml")
    loader, _ = build_stage_dataloader(
        stage_cfg=stage_cfg,
        model_cfg=model_cfg,
        stage_name="text_pretrain",
        batch_cfg=StageBatchConfig(batch_size=2, text_len=32),
    )
    assert loader is not None
    batch = next(iter(loader))
    assert batch["text_input_ids"] is not None
    assert batch["text_labels"] is not None
    assert batch["text_input_ids"].shape[0] == 2


def test_stage2_dataloader_parses_jsonl_with_message_schema(monkeypatch) -> None:
    monkeypatch.setenv("CM_OMNI_MINIMAL_DATA_FALLBACK", "1")
    stage_cfg = load_stage_config(CONFIG_DIR / "model_tiny_debug.yaml", default_stage="omni_pretrain")
    model_cfg = load_cm_omni_config(CONFIG_DIR / "model_tiny_debug.yaml")
    loader, _ = build_stage_dataloader(
        stage_cfg=stage_cfg,
        model_cfg=model_cfg,
        stage_name="omni_pretrain",
        batch_cfg=StageBatchConfig(batch_size=1, text_len=64, image_len=4, audio_len=8, video_len=4),
    )
    assert loader is not None
    batch = next(iter(loader))
    assert batch["text_input_ids"] is not None
    assert batch["image_inputs"] is not None


def test_resolve_eval_paths_defaults_to_minimal_val_split() -> None:
    stage_cfg = load_stage_config(CONFIG_DIR / "model_tiny_debug.yaml", default_stage="talker")
    paths = resolve_stage_data_paths(stage_cfg, stage_name="talker", split="eval")
    assert any(path.endswith("talker_codec_val.jsonl") for path in paths)


def test_production_mode_requires_explicit_strict_tokenizer_path() -> None:
    stage_cfg = load_stage_config(CONFIG_DIR / "stage1_text_pretrain_3b.yaml")
    model_cfg = load_cm_omni_config(CONFIG_DIR / "model_tiny_debug.yaml")
    with pytest.raises((RuntimeError, FileNotFoundError), match="tokenizer"):
        build_stage_dataloader(
            stage_cfg=stage_cfg,
            model_cfg=model_cfg,
            stage_name="text_pretrain",
            batch_cfg=StageBatchConfig(batch_size=1, text_len=16),
            data_paths=[str((Path("cm_omni_minimal_datasets/data/text_pretrain_train.jsonl")).resolve())],
        )


def test_stage2_raw_media_frontend_and_dummy_codec(tmp_path: Path) -> None:
    from PIL import Image
    import soundfile as sf

    image = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    image_path = tmp_path / "sample.png"
    Image.fromarray(image).save(image_path)

    sample_rate = 24000
    t = torch.linspace(0, 1, sample_rate)
    waveform = torch.sin(2.0 * torch.pi * 440.0 * t)
    audio_path = tmp_path / "sample.wav"
    sf.write(str(audio_path), waveform.numpy(), samplerate=sample_rate)

    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text(
        '{"text":"hello omni","image":"%s","audio":"%s"}\n' % (image_path.as_posix(), audio_path.as_posix()),
        encoding="utf-8",
    )

    stage_cfg_path = tmp_path / "stage2_raw.yaml"
    stage_cfg_path.write_text(
        f"""
stage: omni_pretrain
model_config: configs/model_tiny_debug.yaml
data:
  paths:
    - {jsonl_path.as_posix()}
runtime:
  enable_raw_media_frontend: true
  strict_media_frontend: true
  speech_codec_backend: dummy
""".strip()
        + "\n",
        encoding="utf-8",
    )

    stage_cfg = load_stage_config(stage_cfg_path)
    model_cfg = load_cm_omni_config(CONFIG_DIR / "model_tiny_debug.yaml")
    loader, _ = build_stage_dataloader(
        stage_cfg=stage_cfg,
        model_cfg=model_cfg,
        stage_name="omni_pretrain",
        batch_cfg=StageBatchConfig(batch_size=1, text_len=16, image_len=4, audio_len=8, video_len=2),
    )
    assert loader is not None
    batch = next(iter(loader))
    assert batch["image_inputs"] is not None
    assert batch["audio_inputs"] is not None
    assert batch["speech_labels"] is not None
