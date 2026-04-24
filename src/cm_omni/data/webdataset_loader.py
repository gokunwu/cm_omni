"""WebDataset loader with graceful dependency fallback."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, Iterator, Sequence

from torch.utils.data import DataLoader, IterableDataset

try:
    import webdataset as wds  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    wds = None


class EmptyIterableDataset(IterableDataset[Dict[str, Any]]):
    """Fallback iterable that yields nothing when optional deps are missing."""

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(())


class SimpleListIterableDataset(IterableDataset[Dict[str, Any]]):
    """Fallback iterable from in-memory records."""

    def __init__(self, records: Sequence[Dict[str, Any]]) -> None:
        self.records = records

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        return iter(self.records)


def build_webdataset(
    shards: Sequence[str],
    field_mapping: Dict[str, str] | None = None,
) -> IterableDataset[Dict[str, Any]]:
    """Build a WebDataset iterable.

    If `webdataset` is not installed, return an empty dataset and warn once.
    """
    if wds is None:
        warnings.warn(
            "webdataset is not installed. Returning empty dataset as graceful fallback.",
            stacklevel=2,
        )
        return EmptyIterableDataset()

    fields = field_mapping or {"text": "txt", "audio": "npy", "image": "jpg"}

    def _map_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for dst_key, src_key in fields.items():
            if src_key in sample:
                out[dst_key] = sample[src_key]
        return out

    dataset = wds.WebDataset(list(shards), shardshuffle=True).decode("pil").map(_map_sample)
    return dataset


def build_webdataset_loader(
    shards: Sequence[str],
    batch_size: int,
    num_workers: int = 0,
) -> DataLoader[Dict[str, Any]]:
    """Build DataLoader from WebDataset or fallback iterable."""
    dataset = build_webdataset(shards)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
