"""JSONL dataset loaders for text and multimodal metadata."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence

from torch.utils.data import Dataset, IterableDataset

from cm_omni.data.s3_io import download_object_to_temp, has_s3_reader_command


def iter_jsonl(paths: Sequence[str | Path]) -> Iterator[Dict[str, Any]]:
    """Yield JSON objects from one or multiple JSONL files."""
    for path in paths:
        text = str(path).strip()
        if text.startswith("s3://"):
            if not has_s3_reader_command():
                warnings.warn(
                    f"Skipping S3 JSONL path without reader command: {text}",
                    stacklevel=2,
                )
                continue
            tmp = download_object_to_temp(text, suffix=".jsonl")
            try:
                with tmp.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        yield json.loads(line)
            finally:
                tmp.unlink(missing_ok=True)
            continue
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


class JSONLDataset(Dataset[Dict[str, Any]]):
    """Eager JSONL dataset for small/medium local experiments."""

    def __init__(self, paths: Sequence[str | Path], limit: int | None = None) -> None:
        items: List[Dict[str, Any]] = []
        for idx, sample in enumerate(iter_jsonl(paths)):
            items.append(sample)
            if limit is not None and idx + 1 >= limit:
                break
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.items[index]


class JSONLIterable(IterableDataset[Dict[str, Any]]):
    """Streaming JSONL dataset for large corpora."""

    def __init__(self, paths: Sequence[str | Path]) -> None:
        super().__init__()
        self.paths = [Path(p) for p in paths]

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        return iter_jsonl(self.paths)
