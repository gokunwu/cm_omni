#!/usr/bin/env python3
"""Build a local HF tokenizer directory from JSONL corpora."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, List


def _iter_jsonl(paths: Iterable[str]) -> Iterator[dict[str, Any]]:
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def _text_from_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    out: List[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            if content.strip():
                out.append(content.strip())
            continue
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "text":
                continue
            value = item.get("text")
            if isinstance(value, str) and value.strip():
                out.append(value.strip())
    return " ".join(out)


def _record_text(record: dict[str, Any], text_key: str) -> str:
    value = record.get(text_key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    messages_text = _text_from_messages(record.get("messages"))
    if messages_text:
        return messages_text
    return ""


def build_tokenizer(
    jsonl_paths: List[str],
    output_dir: Path,
    vocab_size: int,
    min_frequency: int,
    text_key: str,
) -> None:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers  # type: ignore
    from transformers import PreTrainedTokenizerFast  # type: ignore

    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC()])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=max(vocab_size, len(special_tokens)),
        min_frequency=max(1, min_frequency),
        special_tokens=special_tokens,
        show_progress=True,
    )

    def _iter_texts() -> Iterator[str]:
        for row in _iter_jsonl(jsonl_paths):
            text = _record_text(row, text_key=text_key)
            if text:
                yield text

    tokenizer.train_from_iterator(_iter_texts(), trainer=trainer)

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_json = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_json))

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    hf_tokenizer.save_pretrained(str(output_dir))
    print(f"[tokenizer] saved HF tokenizer to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build local HF tokenizer from JSONL data")
    parser.add_argument("--input-jsonl", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--text-key", type=str, default="text")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_tokenizer(
        jsonl_paths=args.input_jsonl,
        output_dir=Path(args.output_dir),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        text_key=args.text_key,
    )


if __name__ == "__main__":
    main()
