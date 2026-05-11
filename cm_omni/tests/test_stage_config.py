"""Stage config parser tests."""

from __future__ import annotations

from pathlib import Path

from cm_omni.training.stage_config import load_stage_config

CONFIG_DIR = Path("configs")


def test_load_stage1_config_with_nested_sections() -> None:
    cfg = load_stage_config(CONFIG_DIR / "stage1_text_pretrain_3b.yaml")
    assert cfg.stage_name == "text_pretrain"
    assert cfg.optimization.lr > 0
    assert cfg.schedule.total_steps > 0
    assert cfg.data.get_int("micro_batch_size", 0) > 0
    assert cfg.parallel.fsdp is True
    assert cfg.runtime.production_mode is True
    assert cfg.runtime.strict_tokenizer is True
    assert cfg.runtime.strict_data_manifest is True
    assert cfg.runtime.data_manifest_path.endswith("stage1_text_pretrain_3b_manifest.yaml")
    assert cfg.runtime.enable_data_governance is True
    assert cfg.runtime.strict_data_governance is True
    assert cfg.runtime.data_governance_profile_path.endswith("stage1_text_pretrain_3b_governance.yaml")


def test_model_config_path_resolution_from_stage_config() -> None:
    cfg = load_stage_config(CONFIG_DIR / "stage2_omni_pretrain_3b.yaml")
    resolved = cfg.model_config_path(CONFIG_DIR / "stage2_omni_pretrain_3b.yaml")
    assert resolved.exists()
    assert resolved.name == "model_3b_qwen25_omni_style.yaml"
    assert cfg.runtime.strict_media_frontend is True
    assert cfg.runtime.strict_speech_codec is True
    assert cfg.runtime.enable_data_governance is True
    assert cfg.runtime.strict_data_governance is True
