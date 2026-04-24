"""CLI to train a simple local tokenizer for CM-Omni experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from cm_omni.data.tokenizer_utils import build_tokenizer_from_texts


def _iter_texts(paths: list[str], input_format: str) -> Iterable[str]:
    for path in paths:
        p = Path(path)
        if input_format == "txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    yield line.strip()
        elif input_format == "jsonl":
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text", "")
                    if text:
                        yield str(text)
        else:
            raise ValueError(f"Unsupported input format: {input_format}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple whitespace tokenizer.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input text/jsonl files")
    parser.add_argument("--format", choices=["txt", "jsonl"], default="txt")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--output", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    texts = _iter_texts(args.inputs, args.format)
    tokenizer = build_tokenizer_from_texts(texts, vocab_size=args.vocab_size)
    tokenizer.save(args.output)
    print(f"Saved tokenizer vocab to: {args.output}")


if __name__ == "__main__":
    main()
