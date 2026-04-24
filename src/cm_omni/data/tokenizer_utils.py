"""Tokenizer utilities for local development without external model downloads."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass
class SimpleTokenizer:
    """A tiny whitespace tokenizer for offline development and smoke tests."""

    token_to_id: dict[str, int]

    PAD: str = "<pad>"
    BOS: str = "<bos>"
    EOS: str = "<eos>"
    UNK: str = "<unk>"

    @property
    def id_to_token(self) -> dict[int, str]:
        return {idx: tok for tok, idx in self.token_to_id.items()}

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[self.BOS]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.EOS]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.UNK]

    def encode(self, text: str) -> List[int]:
        pieces = text.strip().split()
        return [self.token_to_id.get(piece, self.unk_id) for piece in pieces]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        special = {self.PAD, self.BOS, self.EOS}
        tokens = []
        id_to_token = self.id_to_token
        for idx in ids:
            token = id_to_token.get(int(idx), self.UNK)
            if skip_special and token in special:
                continue
            tokens.append(token)
        return " ".join(tokens)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.token_to_id, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SimpleTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("Tokenizer JSON must be an object.")
        return cls(token_to_id={str(k): int(v) for k, v in data.items()})


def build_tokenizer_from_texts(texts: Iterable[str], vocab_size: int = 32000) -> SimpleTokenizer:
    """Train a simple frequency-based tokenizer vocabulary."""
    special = [SimpleTokenizer.PAD, SimpleTokenizer.BOS, SimpleTokenizer.EOS, SimpleTokenizer.UNK]
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(text.strip().split())

    vocab = special + [tok for tok, _ in counter.most_common(max(vocab_size - len(special), 0))]
    token_to_id = {token: idx for idx, token in enumerate(vocab)}
    return SimpleTokenizer(token_to_id=token_to_id)


def load_or_train_simple_tokenizer(
    vocab_path: str | Path,
    texts: Iterable[str] | None = None,
    vocab_size: int = 32000,
) -> SimpleTokenizer:
    """Load tokenizer if available, else train from provided texts."""
    path = Path(vocab_path)
    if path.exists():
        return SimpleTokenizer.load(path)
    if texts is None:
        raise FileNotFoundError(f"Tokenizer file not found: {path}")
    tokenizer = build_tokenizer_from_texts(texts=texts, vocab_size=vocab_size)
    tokenizer.save(path)
    return tokenizer
