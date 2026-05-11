"""Sample-level preprocessing for multimodal training data."""

from __future__ import annotations

import re
from typing import Any, Dict

import torch
from torch import Tensor

from cm_omni.data.tokenizer_utils import SimpleTokenizer


def normalize_text(text: str) -> str:
    """Normalize whitespace and strip control-style spaces."""
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def text_to_ids(text: str, tokenizer: SimpleTokenizer, add_bos: bool = True, add_eos: bool = True) -> Tensor:
    """Encode normalized text into token IDs."""
    normalized = normalize_text(text)
    ids = tokenizer.encode(normalized)
    if add_bos:
        ids = [tokenizer.bos_id] + ids
    if add_eos:
        ids = ids + [tokenizer.eos_id]
    return torch.tensor(ids, dtype=torch.long)


def to_float_tensor(value: Any) -> Tensor:
    """Convert arbitrary nested list/array-like data into float tensor."""
    return torch.as_tensor(value, dtype=torch.float32)


def process_record(record: Dict[str, Any], tokenizer: SimpleTokenizer) -> Dict[str, Tensor]:
    """Process a single raw record into tensor fields expected by collators."""
    if "text" not in record:
        raise KeyError("Record must contain 'text'")

    out: Dict[str, Tensor] = {
        "text_input_ids": text_to_ids(str(record["text"]), tokenizer=tokenizer),
    }

    if "image" in record and record["image"] is not None:
        out["image_inputs"] = to_float_tensor(record["image"])
    if "audio" in record and record["audio"] is not None:
        out["audio_inputs"] = to_float_tensor(record["audio"])
    if "video" in record and record["video"] is not None:
        out["video_inputs"] = to_float_tensor(record["video"])

    return out
