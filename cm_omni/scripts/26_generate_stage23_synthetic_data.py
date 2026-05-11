#!/usr/bin/env python3
"""Generate local synthetic datasets for stage2/stage3 smoke training."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def _build_stage2_record(index: int, *, seed: int) -> Dict[str, Any]:
    rng = random.Random(seed + index)
    text = (
        f"synthetic omni sample {index}: "
        f"text-image-audio-video joint pretraining with multilingual token stream {rng.randint(0, 9999)}"
    )
    num_frames = rng.randint(12, 24)
    num_codebooks = 8
    codec_tokens: List[List[int]] = []
    for _ in range(num_frames):
        row = [rng.randint(0, 1023) for _ in range(num_codebooks)]
        codec_tokens.append(row)
    return {
        "id": f"stage2_{index:06d}",
        "source": "synthetic_stage2_generator",
        "quality_score": round(0.85 + rng.random() * 0.15, 6),
        "text": text,
        "image": f"synthetic://image/{index:06d}.png",
        "audio": f"synthetic://audio/{index:06d}.wav",
        "video": f"synthetic://video/{index:06d}.mp4",
        "codec_tokens": codec_tokens,
    }


def _build_stage3_record(index: int, *, seed: int) -> Dict[str, Any]:
    rng = random.Random(seed + index * 7)
    text = f"synthetic talker sample {index}: speech-token generation pipeline {rng.randint(0, 99999)}"
    num_frames = rng.randint(18, 36)
    num_codebooks = 8
    codec_tokens: List[List[int]] = []
    for _ in range(num_frames):
        row = [rng.randint(0, 1023) for _ in range(num_codebooks)]
        codec_tokens.append(row)
    return {
        "id": f"stage3_{index:06d}",
        "source": "synthetic_stage3_generator",
        "speaker": f"spk_{rng.randint(1, 12):03d}",
        "sample_rate": 24000,
        "text": text,
        "codec_tokens": codec_tokens,
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic stage2/stage3 datasets")
    parser.add_argument("--output-dir", default="cm_omni_minimal_datasets/data/generated")
    parser.add_argument("--stage2-train", type=int, default=512)
    parser.add_argument("--stage2-eval", type=int, default=64)
    parser.add_argument("--stage3-train", type=int, default=512)
    parser.add_argument("--stage3-eval", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260425)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    stage2_train = [_build_stage2_record(i, seed=args.seed) for i in range(args.stage2_train)]
    stage2_eval = [_build_stage2_record(10_000 + i, seed=args.seed) for i in range(args.stage2_eval)]
    stage3_train = [_build_stage3_record(i, seed=args.seed) for i in range(args.stage3_train)]
    stage3_eval = [_build_stage3_record(10_000 + i, seed=args.seed) for i in range(args.stage3_eval)]

    stage2_train_path = out / "stage2_omni_train.jsonl"
    stage2_eval_path = out / "stage2_omni_eval.jsonl"
    stage3_train_path = out / "stage3_talker_train.jsonl"
    stage3_eval_path = out / "stage3_talker_eval.jsonl"
    _write_jsonl(stage2_train_path, stage2_train)
    _write_jsonl(stage2_eval_path, stage2_eval)
    _write_jsonl(stage3_train_path, stage3_train)
    _write_jsonl(stage3_eval_path, stage3_eval)

    print(f"[synthetic-data] output_dir={out}")
    print(f"[synthetic-data] stage2_train={stage2_train_path} rows={len(stage2_train)}")
    print(f"[synthetic-data] stage2_eval={stage2_eval_path} rows={len(stage2_eval)}")
    print(f"[synthetic-data] stage3_train={stage3_train_path} rows={len(stage3_train)}")
    print(f"[synthetic-data] stage3_eval={stage3_eval_path} rows={len(stage3_eval)}")


if __name__ == "__main__":
    main()

