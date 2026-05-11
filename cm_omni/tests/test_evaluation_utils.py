"""Evaluation helper tests."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from cm_omni.data.collators import OmniBatchCollator
from cm_omni.modeling.configuration_cm_omni import CMOmniConfig
from cm_omni.modeling.omni_model import CMOmniModel
from cm_omni.modeling.talker import TalkerModel
from cm_omni.training.evaluation_utils import evaluate_stage1, evaluate_stage2, evaluate_stage3


def _tiny_cfg() -> CMOmniConfig:
    return CMOmniConfig.from_dict(
        {
            "vocab_size": 128,
            "speech_vocab_size": 32,
            "num_speech_codebooks": 2,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "ffw_multiplier": 2.0,
            "modality": {
                "image_input_dim": 16,
                "audio_input_dim": 8,
                "video_input_dim": 12,
                "audio_block_size": 2,
                "video_block_size": 2,
            },
        }
    )


def test_evaluate_stage1_runs() -> None:
    cfg = _tiny_cfg()
    model = CMOmniModel(cfg)
    loader = DataLoader(
        [
            {"text_input_ids": torch.tensor([1, 2, 3, 4])},
            {"text_input_ids": torch.tensor([1, 2, 3])},
        ],
        batch_size=2,
        collate_fn=OmniBatchCollator(pad_token_id=0),
        shuffle=False,
    )
    metrics = evaluate_stage1(model, loader, device=torch.device("cpu"), precision="fp32", max_batches=2)
    assert metrics.batches >= 1
    assert metrics.total_loss >= 0
    assert metrics.ppl > 0


def test_evaluate_stage2_and_stage3_run() -> None:
    cfg = _tiny_cfg()
    omni = CMOmniModel(cfg)
    talker = TalkerModel(cfg)

    stage2_loader = DataLoader(
        [
            {
                "text_input_ids": torch.tensor([1, 2, 3, 4]),
                "image_inputs": torch.randn(2, cfg.modality.image_input_dim),
                "audio_inputs": torch.randn(4, cfg.modality.audio_input_dim),
                "video_inputs": torch.randn(2, cfg.modality.video_input_dim),
                "speech_labels": torch.randint(0, cfg.speech_vocab_size, (4, cfg.num_speech_codebooks)),
            }
        ],
        batch_size=1,
        collate_fn=OmniBatchCollator(pad_token_id=0),
        shuffle=False,
    )
    metrics2 = evaluate_stage2(
        omni,
        stage2_loader,
        device=torch.device("cpu"),
        precision="fp32",
        max_batches=1,
        text_weight=1.0,
        speech_weight=1.0,
    )
    assert metrics2.batches >= 1
    assert metrics2.total_loss >= 0

    stage3_loader = DataLoader(
        [
            {
                "text_input_ids": torch.tensor([1, 2, 3, 4]),
                "speech_labels": torch.randint(0, cfg.speech_vocab_size, (4, cfg.num_speech_codebooks)),
            }
        ],
        batch_size=1,
        collate_fn=OmniBatchCollator(pad_token_id=0),
        shuffle=False,
    )
    metrics3 = evaluate_stage3(
        talker,
        stage3_loader,
        device=torch.device("cpu"),
        precision="fp32",
        max_batches=1,
        text_weight=1.0,
        speech_weight=1.0,
        d_model=cfg.d_model,
        speech_vocab_size=cfg.speech_vocab_size,
        num_codebooks=cfg.num_speech_codebooks,
    )
    assert metrics3.batches >= 1
    assert metrics3.total_loss >= 0


def test_stage3_eval_handles_all_ignored_codebook_without_nan() -> None:
    cfg = _tiny_cfg()
    talker = TalkerModel(cfg)
    loader = DataLoader(
        [
            {
                "text_input_ids": torch.tensor([1, 2, 3, 4]),
                # Single-codebook labels force the remaining codebooks to be fully ignored (-100).
                "speech_labels": torch.randint(0, cfg.speech_vocab_size, (4, 1)),
            }
        ],
        batch_size=1,
        collate_fn=OmniBatchCollator(pad_token_id=0),
        shuffle=False,
    )
    metrics = evaluate_stage3(
        talker,
        loader,
        device=torch.device("cpu"),
        precision="fp32",
        max_batches=1,
        text_weight=1.0,
        speech_weight=1.0,
        d_model=cfg.d_model,
        speech_vocab_size=cfg.speech_vocab_size,
        num_codebooks=cfg.num_speech_codebooks,
    )
    assert not torch.isnan(torch.tensor(metrics.total_loss))
