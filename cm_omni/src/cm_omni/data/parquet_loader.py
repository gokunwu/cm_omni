"""Parquet dataset loader with optional dependency fallback."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Sequence

from torch.utils.data import Dataset

from cm_omni.data.s3_io import download_object_to_temp, has_s3_reader_command

try:
    import pandas as pd
except Exception:  # pragma: no cover - optional dependency
    pd = None


def read_parquet_records(
    paths: Sequence[str | Path],
    columns: Sequence[str] | None = None,
    limit: int | None = None,
) -> List[Dict[str, Any]]:
    """Read parquet files as records.

    Returns an empty list when pandas/pyarrow is unavailable.
    """
    if pd is None:
        warnings.warn(
            "pandas/pyarrow not installed. Returning empty record list as fallback.",
            stacklevel=2,
        )
        return []

    records: List[Dict[str, Any]] = []
    for path in paths:
        local_path: str | Path = path
        text = str(path).strip()
        tmp: Path | None = None
        if text.startswith("s3://"):
            if not has_s3_reader_command():
                warnings.warn(
                    f"Skipping S3 parquet path without reader command: {text}",
                    stacklevel=2,
                )
                continue
            tmp = download_object_to_temp(text, suffix=".parquet")
            local_path = tmp
        try:
            df = pd.read_parquet(local_path, columns=list(columns) if columns is not None else None)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        for row in df.to_dict(orient="records"):
            records.append(row)
            if limit is not None and len(records) >= limit:
                return records
    return records


class ParquetDataset(Dataset[Dict[str, Any]]):
    """Simple map-style parquet dataset."""

    def __init__(
        self,
        paths: Sequence[str | Path],
        columns: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> None:
        self.records = read_parquet_records(paths=paths, columns=columns, limit=limit)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.records[index]
