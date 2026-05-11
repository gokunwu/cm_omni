"""Tokenizer utilities for local/offline dev and strict production loading."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Protocol


class TokenizerLike(Protocol):
    @property
    def pad_id(self) -> int: ...

    @property
    def bos_id(self) -> int: ...

    @property
    def eos_id(self) -> int: ...

    @property
    def unk_id(self) -> int: ...

    def encode(self, text: str) -> List[int]: ...

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str: ...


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


class HFTokenizerAdapter:
    """Adapter for local HuggingFace tokenizer directories."""

    def __init__(self, path: str | Path) -> None:
        source = Path(path)
        if not source.exists() or not source.is_dir():
            raise FileNotFoundError(f"HF tokenizer directory not found: {source}")
        try:
            from transformers import AutoTokenizer  # type: ignore
        except Exception as exc:
            raise RuntimeError("transformers is required for HF tokenizer loading") from exc

        tokenizer = AutoTokenizer.from_pretrained(
            str(source),
            local_files_only=True,
            use_fast=True,
            trust_remote_code=False,
        )
        self._tokenizer = tokenizer

    @property
    def pad_id(self) -> int:
        if self._tokenizer.pad_token_id is not None:
            return int(self._tokenizer.pad_token_id)
        if self._tokenizer.eos_token_id is not None:
            return int(self._tokenizer.eos_token_id)
        return 0

    @property
    def bos_id(self) -> int:
        if self._tokenizer.bos_token_id is not None:
            return int(self._tokenizer.bos_token_id)
        if self._tokenizer.cls_token_id is not None:
            return int(self._tokenizer.cls_token_id)
        return self.pad_id

    @property
    def eos_id(self) -> int:
        if self._tokenizer.eos_token_id is not None:
            return int(self._tokenizer.eos_token_id)
        if self._tokenizer.sep_token_id is not None:
            return int(self._tokenizer.sep_token_id)
        return self.pad_id

    @property
    def unk_id(self) -> int:
        if self._tokenizer.unk_token_id is not None:
            return int(self._tokenizer.unk_token_id)
        return self.pad_id

    def encode(self, text: str) -> List[int]:
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return [int(i) for i in ids]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        values = [int(i) for i in ids]
        return self._tokenizer.decode(values, skip_special_tokens=skip_special)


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


def load_tokenizer(
    tokenizer_path: str | Path,
    *,
    texts: Iterable[str] | None = None,
    vocab_size: int = 32000,
    allow_train_simple: bool = False,
    allow_simple_file: bool = True,
) -> TokenizerLike:
    """Load tokenizer from local path with explicit fallback policy."""
    path = Path(tokenizer_path)
    if path.exists():
        if path.is_dir():
            return HFTokenizerAdapter(path)
        if path.is_file():
            if not allow_simple_file:
                raise RuntimeError(
                    f"Simple tokenizer file is disabled by policy: {path}. "
                    "Provide a local HF tokenizer directory instead."
                )
            return SimpleTokenizer.load(path)
        raise RuntimeError(f"Unsupported tokenizer path type: {path}")

    if not allow_train_simple:
        raise FileNotFoundError(f"Tokenizer path not found: {path}")
    if texts is None:
        raise FileNotFoundError(f"Tokenizer path not found and no texts available for training: {path}")
    tokenizer = build_tokenizer_from_texts(texts=texts, vocab_size=vocab_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(path)
    return tokenizer
