"""WebDataset loader with graceful dependency fallback."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, Iterator, Sequence

from torch.utils.data import DataLoader, IterableDataset

from cm_omni.data.s3_io import expand_urls, has_s3_reader_command, s3_pipe_url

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
    strict_s3: bool = False,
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
    expanded = expand_urls([str(item) for item in shards])
    normalized: list[str] = []
    needs_s3 = any(item.startswith("s3://") for item in expanded)
    if needs_s3 and not has_s3_reader_command():
        message = (
            "S3 shards detected but no reader command is configured. "
            "Set CM_OMNI_S3_READER_CMD or install awscli/s3cmd."
        )
        if strict_s3:
            raise RuntimeError(message)
        warnings.warn(message, stacklevel=2)
        return EmptyIterableDataset()
    for item in expanded:
        normalized.append(s3_pipe_url(item))

    def _map_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for dst_key, src_key in fields.items():
            if src_key in sample:
                out[dst_key] = sample[src_key]
        return out

    dataset = wds.WebDataset(normalized, shardshuffle=1000).decode("pil").map(_map_sample)
    return dataset


def build_webdataset_loader(
    shards: Sequence[str],
    batch_size: int,
    num_workers: int = 0,
) -> DataLoader[Dict[str, Any]]:
    """Build DataLoader from WebDataset or fallback iterable."""
    dataset = build_webdataset(shards)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
