"""Tokenizer utility tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cm_omni.data.tokenizer_utils import SimpleTokenizer, load_tokenizer


def test_load_tokenizer_from_simple_file(tmp_path: Path) -> None:
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "hello": 4,
    }
    token_file = tmp_path / "simple_tok.json"
    token_file.write_text(json.dumps(vocab), encoding="utf-8")
    tokenizer = load_tokenizer(token_file, allow_train_simple=False, allow_simple_file=True)
    assert isinstance(tokenizer, SimpleTokenizer)
    assert tokenizer.encode("hello")[0] == 4


def test_load_tokenizer_disallow_simple_file_in_strict_mode(tmp_path: Path) -> None:
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    token_file = tmp_path / "simple_tok.json"
    token_file.write_text(json.dumps(vocab), encoding="utf-8")
    with pytest.raises(RuntimeError, match="disabled by policy"):
        load_tokenizer(token_file, allow_train_simple=False, allow_simple_file=False)
