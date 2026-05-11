"""Debug inference entrypoint for tiny CPU smoke tests."""

from __future__ import annotations

import argparse

import torch

from cm_omni.modeling.configuration_cm_omni import load_cm_omni_config
from cm_omni.modeling.omni_model import CMOmniModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single debug forward for CM-Omni.")
    parser.add_argument("--config", required=True, help="Model YAML config path")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--text-len", type=int, default=16)
    parser.add_argument("--image-len", type=int, default=4)
    parser.add_argument("--audio-len", type=int, default=12)
    parser.add_argument("--video-len", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_cm_omni_config(args.config)

    model = CMOmniModel(cfg)
    model.eval()

    with torch.no_grad():
        text_input_ids = torch.randint(0, cfg.vocab_size, (args.batch_size, args.text_len))
        image_inputs = torch.randn(args.batch_size, args.image_len, cfg.modality.image_input_dim)
        audio_inputs = torch.randn(args.batch_size, args.audio_len, cfg.modality.audio_input_dim)
        video_inputs = torch.randn(args.batch_size, args.video_len, cfg.modality.video_input_dim)

        out = model(
            text_input_ids=text_input_ids,
            image_inputs=image_inputs,
            audio_inputs=audio_inputs,
            video_inputs=video_inputs,
            text_labels=text_input_ids,
        )

    print("hidden_states:", tuple(out.hidden_states.shape))
    print("text_logits:", tuple(out.text_logits.shape))
    print("speech_logits:", tuple(out.speech_logits.shape))
    print("loss_dict:", out.loss_dict)


if __name__ == "__main__":
    main()
