"""Configuration parse/consistency tests."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from cm_omni.modeling.configuration_cm_omni import CMOmniConfig

CONFIG_DIR = Path("configs")


def _load_yaml(path: Path) -> dict[str, object]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"YAML root must be object: {path}"
    return data


def test_model_configs_parse_as_cm_omni_config() -> None:
    model_paths = [
        CONFIG_DIR / "model_tiny_debug.yaml",
        CONFIG_DIR / "model_3b_qwen25_omni_style.yaml",
    ]
    for path in model_paths:
        cfg = CMOmniConfig.from_yaml(path)
        assert cfg.vocab_size > 0
        assert cfg.d_model > 0
        assert cfg.n_layers > 0
        assert cfg.n_heads > 0


def test_stage_configs_are_well_formed_and_reference_existing_model_config() -> None:
    stage_paths = [
        CONFIG_DIR / "stage1_text_pretrain_3b.yaml",
        CONFIG_DIR / "stage2_omni_pretrain_3b.yaml",
        CONFIG_DIR / "stage3_talker_3b.yaml",
    ]
    for path in stage_paths:
        data = _load_yaml(path)
        assert "stage" in data
        assert "model_config" in data
        assert "optimization" in data
        assert "schedule" in data
        assert "data" in data
        model_cfg = Path(str(data["model_config"]))
        assert model_cfg.exists(), f"missing model config referenced by {path}: {model_cfg}"


def test_long_context_overlay_and_deepspeed_config_parse() -> None:
    overlay = _load_yaml(CONFIG_DIR / "long_context_128k.yaml")
    assert overlay.get("max_position_embeddings") == 131072
    rope_scaling = overlay.get("rope_scaling")
    assert isinstance(rope_scaling, dict)
    assert rope_scaling.get("enabled") is True

    deepspeed_cfg = json.loads((CONFIG_DIR / "deepspeed_zero3_bf16.json").read_text(encoding="utf-8"))
    assert isinstance(deepspeed_cfg, dict)
    assert "zero_optimization" in deepspeed_cfg
    assert deepspeed_cfg["zero_optimization"]["stage"] == 3
