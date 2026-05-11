#!/usr/bin/env python3
"""Initialize a local HF Encodec checkpoint directory (random init)."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize local hf_encodec checkpoint directory")
    parser.add_argument("--output-dir", type=str, default="checkpoints/codecs/encodec_24khz")
    parser.add_argument("--sampling-rate", type=int, default=24000)
    parser.add_argument("--codebook-size", type=int, default=1024)
    parser.add_argument("--bandwidth", type=float, default=6.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from transformers import EncodecConfig, EncodecModel  # type: ignore

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = EncodecConfig(
        sampling_rate=args.sampling_rate,
        codebook_size=args.codebook_size,
        target_bandwidths=[float(args.bandwidth)],
    )
    model = EncodecModel(config)
    model.save_pretrained(str(output_dir))
    print(f"[codec] saved random-init hf_encodec checkpoint to {output_dir}")


if __name__ == "__main__":
    main()
