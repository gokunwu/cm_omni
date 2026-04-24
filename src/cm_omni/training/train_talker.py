"""Stage-3 Talker training entrypoint (streaming speech/text heads)."""

from __future__ import annotations

import argparse
import os

import torch
from torch.optim import AdamW

from cm_omni.modeling.configuration_cm_omni import load_cm_omni_config
from cm_omni.modeling.talker import TalkerModel
from cm_omni.training.deepspeed_utils import initialize_deepspeed
from cm_omni.training.fsdp_utils import (
    cleanup_distributed,
    is_linux_gpu_env,
    is_main_process,
    maybe_wrap_fsdp,
    setup_distributed,
)
from cm_omni.training.loss_monitor import LossMonitor


def enforce_offline_mode() -> None:
    """Disable remote model downloads by default."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("CM_OMNI_ALLOW_MODEL_DOWNLOAD", "0")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-3 Talker training for CM-Omni")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--use-fsdp", action="store_true")
    parser.add_argument("--use-deepspeed", action="store_true")
    parser.add_argument("--deepspeed-config", type=str, default="configs/deepspeed_zero3_bf16.json")
    return parser.parse_args()


def main() -> None:
    enforce_offline_mode()
    args = parse_args()

    torch.manual_seed(args.seed)
    ctx = setup_distributed()

    device = torch.device("cuda", ctx.local_rank) if is_linux_gpu_env() else torch.device("cpu")

    cfg = load_cm_omni_config(args.config)
    model = TalkerModel(cfg).to(device)
    model = maybe_wrap_fsdp(model, enable_fsdp=args.use_fsdp)

    optimizer = AdamW(model.parameters(), lr=args.lr)

    engine = None
    if args.use_deepspeed:
        engine, optimizer = initialize_deepspeed(
            model=model,
            optimizer=optimizer,
            model_parameters=model.parameters(),
            config_path=args.deepspeed_config,
        )

    monitor = LossMonitor(window_size=20)

    for step in range(1, args.steps + 1):
        hidden_states = torch.randn(args.batch_size, args.seq_len, cfg.d_model, device=device)
        text_labels = torch.randint(0, cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
        speech_labels = torch.randint(
            0,
            cfg.speech_vocab_size,
            (args.batch_size, args.seq_len, cfg.num_speech_codebooks),
            device=device,
        )

        if engine is not None:
            output = engine(hidden_states=hidden_states, text_labels=text_labels, speech_labels=speech_labels)
            loss = output.loss
            assert loss is not None
            engine.backward(loss)
            engine.step()
        else:
            output = model(hidden_states=hidden_states, text_labels=text_labels, speech_labels=speech_labels)
            loss = output.loss
            assert loss is not None
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        monitor.update(
            total_loss=float(loss.detach().cpu()),
            text_loss=float(output.text_loss.detach().cpu()) if output.text_loss is not None else 0.0,
            speech_loss=float(output.speech_loss.detach().cpu()) if output.speech_loss is not None else 0.0,
        )

        if step % args.log_every == 0 and is_main_process(ctx):
            print(
                f"[stage3][step {step}] "
                f"{monitor.format_line(['total_loss', 'text_loss', 'speech_loss'])}"
            )

    if is_main_process(ctx):
        print("[stage3] done")

    cleanup_distributed()


if __name__ == "__main__":
    main()
