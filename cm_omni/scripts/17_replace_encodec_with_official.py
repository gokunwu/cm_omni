#!/usr/bin/env python3
"""Replace local hf_encodec checkpoint with official pretrained weights."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replace local Encodec checkpoint with official pretrained weights")
    parser.add_argument("--model-id", type=str, default="facebook/encodec_24khz")
    parser.add_argument("--output-dir", type=str, default="checkpoints/codecs/encodec_24khz")
    parser.add_argument("--backup-suffix", type=str, default=".bak_random_init")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from transformers import EncodecModel  # type: ignore

    output_dir = Path(args.output_dir)
    backup_dir = Path(f"{args.output_dir}{args.backup_suffix}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    if output_dir.exists():
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.move(str(output_dir), str(backup_dir))
        print(f"[codec] backup previous checkpoint -> {backup_dir}")

    model = EncodecModel.from_pretrained(
        args.model_id,
        local_files_only=False,
        trust_remote_code=False,
    )
    model.save_pretrained(str(output_dir))
    print(f"[codec] downloaded and saved official checkpoint: {args.model_id} -> {output_dir}")


if __name__ == "__main__":
    main()
