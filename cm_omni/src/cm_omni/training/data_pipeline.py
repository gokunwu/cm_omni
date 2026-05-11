"""Stage-aware dataloader builders for training entrypoints."""

from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import torch
import torch.distributed as dist
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler

from cm_omni.data.collators import OmniBatchCollator
from cm_omni.data.jsonl_loader import iter_jsonl
from cm_omni.data.media_frontends import (
    load_audio_feature_sequence,
    load_audio_waveform,
    load_image_feature_sequence,
    load_video_feature_sequence,
)
from cm_omni.data.parquet_loader import read_parquet_records
from cm_omni.data.tokenizer_utils import SimpleTokenizer, load_tokenizer
from cm_omni.data.webdataset_loader import build_webdataset
from cm_omni.modeling.configuration_cm_omni import CMOmniConfig
from cm_omni.modeling.speech_codec import SpeechCodecConfig, SpeechCodecTokenizer, build_speech_codec
from cm_omni.data_governance import apply_data_governance
from cm_omni.training.stage_config import StageConfig


@dataclass
class StageBatchConfig:
    batch_size: int
    text_len: int
    image_len: int = 0
    audio_len: int = 0
    video_len: int = 0
    num_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int = 2
    pack_text_sequences: bool = False


class _ListDataset(Dataset[Dict[str, Tensor]]):
    def __init__(self, samples: Sequence[Dict[str, Tensor]]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        return self.samples[index]


class _StageSampleIterableDataset(IterableDataset[Dict[str, Tensor]]):
    """Streaming sample builder to avoid materializing all training samples in memory."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        *,
        stage_name: str,
        tokenizer: Any,
        model_cfg: CMOmniConfig,
        batch_cfg: StageBatchConfig,
        data_root: Path,
        use_raw_media_frontend: bool,
        strict_media_frontend: bool,
        speech_codec: SpeechCodecTokenizer | None,
    ) -> None:
        super().__init__()
        self.records = records
        self.stage_name = stage_name
        self.tokenizer = tokenizer
        self.model_cfg = model_cfg
        self.batch_cfg = batch_cfg
        self.data_root = data_root
        self.use_raw_media_frontend = use_raw_media_frontend
        self.strict_media_frontend = strict_media_frontend
        self.speech_codec = speech_codec

    def __iter__(self) -> Iterator[Dict[str, Tensor]]:
        worker = get_worker_info()
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if worker is None:
            start = rank
            step = world_size
        else:
            start = rank * worker.num_workers + worker.id
            step = world_size * worker.num_workers
        if self.stage_name == "text_pretrain" and self.batch_cfg.pack_text_sequences:
            packed_buffer: list[int] = []
            target_len = max(2, int(self.batch_cfg.text_len))
            for index in range(start, len(self.records), step):
                sample = _build_sample_stage1(
                    self.records[index],
                    tokenizer=self.tokenizer,
                    model_cfg=self.model_cfg,
                    batch_cfg=self.batch_cfg,
                )
                ids = sample["text_input_ids"].tolist()
                if not ids:
                    continue
                if packed_buffer and packed_buffer[-1] == self.tokenizer.eos_id and ids[0] == self.tokenizer.bos_id:
                    ids = ids[1:]
                packed_buffer.extend(ids)
                while len(packed_buffer) >= target_len:
                    chunk = packed_buffer[:target_len]
                    packed_buffer = packed_buffer[target_len:]
                    yield {"text_input_ids": torch.as_tensor(chunk, dtype=torch.long)}
            if packed_buffer:
                if packed_buffer[0] != self.tokenizer.bos_id:
                    packed_buffer = [self.tokenizer.bos_id] + packed_buffer
                if packed_buffer[-1] != self.tokenizer.eos_id:
                    packed_buffer = packed_buffer + [self.tokenizer.eos_id]
                yield {"text_input_ids": torch.as_tensor(packed_buffer[:target_len], dtype=torch.long)}
            return

        for index in range(start, len(self.records), step):
            record = self.records[index]
            if self.stage_name == "text_pretrain":
                yield _build_sample_stage1(record, tokenizer=self.tokenizer, model_cfg=self.model_cfg, batch_cfg=self.batch_cfg)
            elif self.stage_name == "omni_pretrain":
                yield _build_sample_stage2(
                    record,
                    tokenizer=self.tokenizer,
                    model_cfg=self.model_cfg,
                    batch_cfg=self.batch_cfg,
                    data_root=self.data_root,
                    use_raw_media_frontend=self.use_raw_media_frontend,
                    strict_media_frontend=self.strict_media_frontend,
                    speech_codec=self.speech_codec,
                )
            elif self.stage_name == "talker":
                yield _build_sample_stage3(
                    record,
                    tokenizer=self.tokenizer,
                    model_cfg=self.model_cfg,
                    batch_cfg=self.batch_cfg,
                    data_root=self.data_root,
                    speech_codec=self.speech_codec,
                )


def _as_path_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for item in value:
            out.extend(_as_path_list(item))
        return out
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if "," in text:
            return [piece.strip() for piece in text.split(",") if piece.strip()]
        return [text]
    return []


def _text_from_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    texts: List[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            if content.strip():
                texts.append(content.strip())
            continue
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
    return " ".join(texts)


def _first_path_from_messages(messages: Any, media_type: str) -> Optional[str]:
    if not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") != media_type:
                continue
            path = item.get("path")
            if isinstance(path, str) and path.strip():
                return path.strip()
    return None


def _record_text(record: Dict[str, Any]) -> str:
    if "text" in record and record["text"] is not None:
        return str(record["text"])
    text = _text_from_messages(record.get("messages"))
    if text:
        return text
    if "prompt" in record and record["prompt"] is not None:
        return str(record["prompt"])
    return json.dumps(record, ensure_ascii=False)


def _resolve_path(raw_path: str, data_root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    root_candidate = (data_root / raw_path).resolve()
    if root_candidate.exists():
        return root_candidate
    return (Path.cwd() / raw_path).resolve()


def _deterministic_feature(seed_bytes: bytes, seq_len: int, feat_dim: int) -> Tensor:
    digest = hashlib.sha256(seed_bytes).digest()
    seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((seq_len, feat_dim), generator=generator, dtype=torch.float32) * 0.02


def _fit_feature_tensor(value: Tensor, seq_len: int, feat_dim: int) -> Tensor:
    tensor = value.to(torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim > 2:
        tensor = tensor.reshape(tensor.shape[0], -1)

    if tensor.shape[-1] < feat_dim:
        pad = torch.zeros((tensor.shape[0], feat_dim - tensor.shape[-1]), dtype=tensor.dtype)
        tensor = torch.cat([tensor, pad], dim=-1)
    elif tensor.shape[-1] > feat_dim:
        tensor = tensor[:, :feat_dim]

    if tensor.shape[0] < seq_len:
        repeat = (seq_len + tensor.shape[0] - 1) // max(tensor.shape[0], 1)
        tensor = tensor.repeat(repeat, 1)
    tensor = tensor[:seq_len, :]
    return tensor


def _to_modality_tensor(
    source: Any,
    seq_len: int,
    feat_dim: int,
    data_root: Path,
    salt: str,
    use_raw_media_frontend: bool,
    strict_media_frontend: bool,
) -> Optional[Tensor]:
    if source is None:
        return None

    if isinstance(source, Tensor):
        return _fit_feature_tensor(source, seq_len=seq_len, feat_dim=feat_dim)

    if isinstance(source, (list, tuple)):
        tensor = torch.as_tensor(source, dtype=torch.float32)
        return _fit_feature_tensor(tensor, seq_len=seq_len, feat_dim=feat_dim)

    if hasattr(source, "__array__"):
        tensor = torch.as_tensor(source, dtype=torch.float32)
        return _fit_feature_tensor(tensor, seq_len=seq_len, feat_dim=feat_dim)

    if isinstance(source, str) and source.strip():
        resolved = _resolve_path(source.strip(), data_root=data_root)
        if use_raw_media_frontend and resolved.exists():
            try:
                if salt == "image":
                    return load_image_feature_sequence(resolved, seq_len=seq_len, feat_dim=feat_dim)
                if salt == "audio":
                    return load_audio_feature_sequence(resolved, seq_len=seq_len, feat_dim=feat_dim)
                if salt == "video":
                    return load_video_feature_sequence(resolved, seq_len=seq_len, feat_dim=feat_dim)
            except Exception as exc:
                if strict_media_frontend:
                    raise RuntimeError(
                        f"Raw media frontend failed for {salt} path '{resolved}' in strict mode"
                    ) from exc
                warnings.warn(
                    f"Raw media frontend failed for {salt} path '{resolved}', falling back to deterministic features: {exc!r}",
                    stacklevel=2,
                )
        if strict_media_frontend and use_raw_media_frontend and not resolved.exists():
            raise RuntimeError(f"Raw media path does not exist in strict mode: {source.strip()}")
        if resolved.exists():
            seed_bytes = resolved.read_bytes()[:1024 * 1024] + salt.encode("utf-8")
        else:
            seed_bytes = source.strip().encode("utf-8") + salt.encode("utf-8")
        return _deterministic_feature(seed_bytes, seq_len=seq_len, feat_dim=feat_dim)

    return None


def _to_speech_labels(
    source: Any,
    seq_len: int,
    num_codebooks: int,
    speech_vocab_size: int,
) -> Optional[Tensor]:
    if source is None:
        return None

    tensor = torch.as_tensor(source, dtype=torch.long)
    if tensor.ndim == 0:
        tensor = tensor.view(1, 1)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(-1)
    elif tensor.ndim == 2:
        if tensor.shape[1] == num_codebooks:
            pass
        elif tensor.shape[0] == num_codebooks and tensor.shape[1] != num_codebooks:
            tensor = tensor.transpose(0, 1)
        elif tensor.shape[1] == 1:
            pass
        else:
            tensor = tensor[:, :1]
    else:
        tensor = tensor.reshape(tensor.shape[0], -1)

    if tensor.shape[1] < num_codebooks:
        pad = torch.full((tensor.shape[0], num_codebooks - tensor.shape[1]), -100, dtype=torch.long)
        tensor = torch.cat([tensor, pad], dim=1)
    elif tensor.shape[1] > num_codebooks:
        tensor = tensor[:, :num_codebooks]

    valid = tensor >= 0
    tensor = tensor.clone()
    tensor[valid] = tensor[valid] % speech_vocab_size

    if tensor.shape[0] < seq_len:
        pad = torch.full((seq_len - tensor.shape[0], num_codebooks), -100, dtype=torch.long)
        tensor = torch.cat([tensor, pad], dim=0)
    tensor = tensor[:seq_len, :]
    return tensor


def _maybe_codec_tokens_from_audio(
    audio_source: Any,
    *,
    data_root: Path,
    speech_codec: SpeechCodecTokenizer | None,
) -> Optional[Tensor]:
    if speech_codec is None:
        return None
    if not isinstance(audio_source, str) or not audio_source.strip():
        return None
    resolved = _resolve_path(audio_source.strip(), data_root=data_root)
    if not resolved.exists():
        return None
    waveform = load_audio_waveform(resolved, sample_rate=24000)
    with torch.no_grad():
        tokens = speech_codec.encode(waveform)
    if tokens.ndim != 3 or tokens.size(0) == 0:
        return None
    return tokens[0]


def _records_from_jsonl(paths: Sequence[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not paths:
        return out
    out.extend(iter_jsonl(paths))
    return out


def _records_from_parquet(paths: Sequence[str]) -> List[Dict[str, Any]]:
    if not paths:
        return []
    return read_parquet_records(paths)


def _records_from_webdataset(
    paths: Sequence[str],
    strict_s3: bool = False,
) -> List[Dict[str, Any]]:
    if not paths:
        return []
    try:
        dataset = build_webdataset(paths, strict_s3=strict_s3)
        records: List[Dict[str, Any]] = []
        for sample in dataset:
            if isinstance(sample, dict):
                records.append(sample)
        return records
    except Exception as exc:
        warnings.warn(f"Failed to iterate webdataset shards: {exc!r}", stacklevel=2)
        return []


def _existing_local_paths(paths: Sequence[str], data_root: Path) -> List[str]:
    existing: List[str] = []
    for raw in paths:
        text = raw.strip()
        if not text:
            continue
        if text.startswith("s3://"):
            existing.append(text)
            continue
        resolved = _resolve_path(text, data_root=data_root)
        if resolved.exists():
            existing.append(str(resolved))
            continue
        matches = list(Path.cwd().glob(text))
        for match in matches:
            if match.is_file():
                existing.append(str(match.resolve()))
    return existing


def _default_minimal_jsonl(stage_name: str, split: str = "train") -> List[str]:
    base = Path("cm_omni_minimal_datasets/data")
    mapping = {
        ("text_pretrain", "train"): base / "text_pretrain_train.jsonl",
        ("text_pretrain", "eval"): base / "text_pretrain_val.jsonl",
        ("omni_pretrain", "train"): base / "omni_sft_train.jsonl",
        ("omni_pretrain", "eval"): base / "omni_sft_val.jsonl",
        ("talker", "train"): base / "talker_codec_train.jsonl",
        ("talker", "eval"): base / "talker_codec_val.jsonl",
    }
    path = mapping.get((stage_name, split))
    if path is None or not path.exists():
        return []
    return [str(path.resolve())]


def resolve_stage_data_paths(
    stage_cfg: StageConfig,
    stage_name: str,
    split: str = "train",
    explicit_paths: Sequence[str] | None = None,
) -> List[str]:
    if explicit_paths:
        return list(explicit_paths)

    data_raw = stage_cfg.data.raw
    if split == "eval":
        keys = [
            "val_paths",
            "val_jsonl",
            "eval_paths",
            "eval_jsonl",
            "validation_paths",
            "validation_jsonl",
        ]
    else:
        keys = [
            "paths",
            "jsonl_paths",
            "train_jsonl",
            "jsonl",
            "text_jsonl",
            "shards",
        ]
    gathered: List[str] = []
    for key in keys:
        gathered.extend(_as_path_list(data_raw.get(key)))

    if gathered:
        return gathered
    return _default_minimal_jsonl(stage_name, split=split)


def _build_sample_stage1(
    record: Dict[str, Any],
    tokenizer: Any,
    model_cfg: CMOmniConfig,
    batch_cfg: StageBatchConfig,
) -> Dict[str, Tensor]:
    text = _record_text(record)
    token_ids = tokenizer.encode(text.strip())
    ids = [tokenizer.bos_id] + token_ids[: max(batch_cfg.text_len - 2, 0)] + [tokenizer.eos_id]
    text_ids = torch.as_tensor(ids, dtype=torch.long)
    if text_ids.numel() == 0:
        text_ids = torch.tensor([tokenizer.bos_id, tokenizer.eos_id], dtype=torch.long)
    text_ids = text_ids % model_cfg.vocab_size
    return {"text_input_ids": text_ids}


def _build_sample_stage2(
    record: Dict[str, Any],
    tokenizer: Any,
    model_cfg: CMOmniConfig,
    batch_cfg: StageBatchConfig,
    data_root: Path,
    use_raw_media_frontend: bool,
    strict_media_frontend: bool,
    speech_codec: SpeechCodecTokenizer | None,
) -> Dict[str, Tensor]:
    sample = _build_sample_stage1(record, tokenizer=tokenizer, model_cfg=model_cfg, batch_cfg=batch_cfg)
    messages = record.get("messages")
    image_source = record.get("image", _first_path_from_messages(messages, "image"))
    audio_source = record.get("audio", _first_path_from_messages(messages, "audio"))
    video_source = record.get("video", _first_path_from_messages(messages, "video"))

    image_tensor = _to_modality_tensor(
        source=image_source,
        seq_len=max(batch_cfg.image_len, 1),
        feat_dim=model_cfg.modality.image_input_dim,
        data_root=data_root,
        salt="image",
        use_raw_media_frontend=use_raw_media_frontend,
        strict_media_frontend=strict_media_frontend,
    )
    if image_tensor is not None and batch_cfg.image_len > 0:
        sample["image_inputs"] = image_tensor[: batch_cfg.image_len]

    audio_tensor = _to_modality_tensor(
        source=audio_source,
        seq_len=max(batch_cfg.audio_len, 1),
        feat_dim=model_cfg.modality.audio_input_dim,
        data_root=data_root,
        salt="audio",
        use_raw_media_frontend=use_raw_media_frontend,
        strict_media_frontend=strict_media_frontend,
    )
    if audio_tensor is not None and batch_cfg.audio_len > 0:
        sample["audio_inputs"] = audio_tensor[: batch_cfg.audio_len]

    video_tensor = _to_modality_tensor(
        source=video_source,
        seq_len=max(batch_cfg.video_len, 1),
        feat_dim=model_cfg.modality.video_input_dim,
        data_root=data_root,
        salt="video",
        use_raw_media_frontend=use_raw_media_frontend,
        strict_media_frontend=strict_media_frontend,
    )
    if video_tensor is not None and batch_cfg.video_len > 0:
        sample["video_inputs"] = video_tensor[: batch_cfg.video_len]

    speech_source = record.get("codec_tokens", record.get("speech_labels"))
    if speech_source is None:
        speech_source = _maybe_codec_tokens_from_audio(audio_source, data_root=data_root, speech_codec=speech_codec)
    speech = _to_speech_labels(
        source=speech_source,
        seq_len=sample["text_input_ids"].shape[0],
        num_codebooks=model_cfg.num_speech_codebooks,
        speech_vocab_size=model_cfg.speech_vocab_size,
    )
    if speech is not None:
        sample["speech_labels"] = speech

    return sample


def _build_sample_stage3(
    record: Dict[str, Any],
    tokenizer: Any,
    model_cfg: CMOmniConfig,
    batch_cfg: StageBatchConfig,
    data_root: Path,
    speech_codec: SpeechCodecTokenizer | None,
) -> Dict[str, Tensor]:
    sample = _build_sample_stage1(record, tokenizer=tokenizer, model_cfg=model_cfg, batch_cfg=batch_cfg)
    seq_len = sample["text_input_ids"].shape[0]
    messages = record.get("messages")
    audio_source = record.get("audio", _first_path_from_messages(messages, "audio"))
    speech_source = record.get("codec_tokens", record.get("speech_labels"))
    if speech_source is None:
        speech_source = _maybe_codec_tokens_from_audio(audio_source, data_root=data_root, speech_codec=speech_codec)
    speech = _to_speech_labels(
        source=speech_source,
        seq_len=seq_len,
        num_codebooks=model_cfg.num_speech_codebooks,
        speech_vocab_size=model_cfg.speech_vocab_size,
    )
    if speech is not None:
        sample["speech_labels"] = speech
    return sample


def build_stage_dataloader(
    stage_cfg: StageConfig,
    model_cfg: CMOmniConfig,
    stage_name: str,
    batch_cfg: StageBatchConfig,
    data_paths: Sequence[str] | None = None,
    tokenizer_path: str = "",
    split: str = "train",
    shuffle: bool = True,
) -> tuple[Optional[DataLoader[Dict[str, Optional[Tensor]]]], Optional[DistributedSampler]]:
    data_root = Path(stage_cfg.runtime.data_root).resolve() if stage_cfg.runtime.data_root else Path.cwd()
    env_production_mode = os.environ.get("CM_OMNI_PRODUCTION_MODE", "0") == "1"
    production_mode = bool(stage_cfg.runtime.production_mode or env_production_mode)
    strict_tokenizer = bool(stage_cfg.runtime.strict_tokenizer or production_mode)
    strict_dependencies = bool(stage_cfg.runtime.strict_dependencies or production_mode)
    use_raw_media_frontend = bool(stage_cfg.runtime.enable_raw_media_frontend or production_mode)
    strict_media_frontend = bool(stage_cfg.runtime.strict_media_frontend or production_mode)
    strict_speech_codec = bool(stage_cfg.runtime.strict_speech_codec or production_mode)
    strict_data_governance = bool(stage_cfg.runtime.strict_data_governance)
    enable_data_governance = bool(stage_cfg.runtime.enable_data_governance or strict_data_governance)
    requested_paths = resolve_stage_data_paths(
        stage_cfg,
        stage_name=stage_name,
        split=split,
        explicit_paths=data_paths,
    )
    if production_mode and not data_paths and requested_paths == _default_minimal_jsonl(stage_name, split=split):
        raise RuntimeError(
            f"Production mode requires explicit {split} data paths for stage '{stage_name}'. "
            "Set stage config data paths or pass --data-paths."
        )
    local_paths = _existing_local_paths(requested_paths, data_root=data_root)
    allow_minimal_fallback = os.environ.get("CM_OMNI_MINIMAL_DATA_FALLBACK", "0") == "1" and not production_mode
    if not local_paths and not data_paths and allow_minimal_fallback:
        fallback_paths = _default_minimal_jsonl(stage_name, split=split)
        local_paths = _existing_local_paths(fallback_paths, data_root=Path.cwd())

    parquet_paths = [p for p in local_paths if p.endswith(".parquet")]
    jsonl_paths = [p for p in local_paths if p.endswith(".jsonl")]
    shard_paths = [p for p in local_paths if p.endswith(".tar") or p.startswith("s3://")]
    if strict_dependencies:
        if parquet_paths:
            for dep in ("pandas", "pyarrow"):
                try:
                    importlib.import_module(dep)
                except Exception as exc:
                    raise RuntimeError(
                        f"Strict dependency mode: '{dep}' is required for parquet input."
                    ) from exc
        if shard_paths:
            try:
                importlib.import_module("webdataset")
            except Exception as exc:
                raise RuntimeError("Strict dependency mode: 'webdataset' is required for shard input.") from exc
        if use_raw_media_frontend:
            for dep in ("PIL", "torchaudio", "decord"):
                try:
                    importlib.import_module(dep)
                except Exception as exc:
                    raise RuntimeError(
                        f"Strict dependency mode: '{dep}' is required for raw media frontend."
                    ) from exc

    records = list(
        itertools.chain(
            _records_from_jsonl(jsonl_paths),
            _records_from_parquet(parquet_paths),
            _records_from_webdataset(shard_paths, strict_s3=bool(production_mode or strict_dependencies)),
        )
    )
    if not records and allow_minimal_fallback and not data_paths:
        fallback_paths = _default_minimal_jsonl(stage_name, split=split)
        fallback_local = _existing_local_paths(fallback_paths, data_root=Path.cwd())
        records = list(itertools.chain(_records_from_jsonl(fallback_local), _records_from_parquet([])))

    if not records:
        warnings.warn(
            f"No records found for stage '{stage_name}'.",
            stacklevel=2,
        )
        return None, None

    if enable_data_governance:
        records, governance_report = apply_data_governance(
            records,
            stage_name=stage_name,
            split=split,
            profile_path=stage_cfg.runtime.data_governance_profile_path,
            strict=strict_data_governance,
            data_root=data_root,
            report_dir=stage_cfg.runtime.data_governance_report_dir,
        )
        warning_text = governance_report.get("warning")
        if isinstance(warning_text, str) and warning_text.strip():
            warnings.warn(f"data governance warning: {warning_text}", stacklevel=2)
        if not records:
            if strict_data_governance:
                raise RuntimeError(
                    f"Strict data governance removed all records for stage '{stage_name}' split='{split}'."
                )
            warnings.warn(
                f"Data governance removed all records for stage '{stage_name}' split='{split}'.",
                stacklevel=2,
            )
            return None, None

    texts = [_record_text(record) for record in records] if not strict_tokenizer else []
    tokenizer_file = Path(tokenizer_path) if tokenizer_path else Path("checkpoints/tokenizers") / f"{stage_name}_simple_tokenizer.json"
    if strict_tokenizer and not tokenizer_path:
        raise RuntimeError(
            f"Strict tokenizer mode for stage '{stage_name}' requires --tokenizer-path or runtime.tokenizer_path."
        )
    tokenizer = load_tokenizer(
        tokenizer_path=tokenizer_file,
        texts=texts,
        vocab_size=min(max(model_cfg.vocab_size, 1024), 32000),
        allow_train_simple=not strict_tokenizer,
        allow_simple_file=not strict_tokenizer,
    )
    if strict_tokenizer and isinstance(tokenizer, SimpleTokenizer):
        raise RuntimeError(
            f"Strict tokenizer mode for stage '{stage_name}' disallows SimpleTokenizer. "
            f"Provide a local HF tokenizer directory, got file: {tokenizer_file}"
        )

    speech_codec_backend = stage_cfg.runtime.speech_codec_backend.strip()
    speech_codec_path = stage_cfg.runtime.speech_codec_path.strip()
    need_codec = stage_name in {"omni_pretrain", "talker"}
    if need_codec and strict_speech_codec and not speech_codec_backend:
        raise RuntimeError(
            f"Strict speech codec mode for stage '{stage_name}' requires runtime.speech_codec_backend."
        )
    speech_codec = build_speech_codec(
        speech_codec_backend,
        model_path=speech_codec_path,
        config=SpeechCodecConfig(
            codebook_size=model_cfg.speech_vocab_size,
            num_codebooks=model_cfg.num_speech_codebooks,
        ),
        bandwidth=float(stage_cfg.runtime.speech_codec_bandwidth),
        strict=bool(need_codec and strict_speech_codec),
    )

    collator = OmniBatchCollator(pad_token_id=model_cfg.pad_token_id)
    is_distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if split == "train":
        dataset = _StageSampleIterableDataset(
            records,
            stage_name=stage_name,
            tokenizer=tokenizer,
            model_cfg=model_cfg,
            batch_cfg=batch_cfg,
            data_root=data_root,
            use_raw_media_frontend=use_raw_media_frontend,
            strict_media_frontend=strict_media_frontend,
            speech_codec=speech_codec,
        )
        train_loader_kwargs: Dict[str, Any] = {
            "batch_size": batch_cfg.batch_size,
            "shuffle": False,
            "num_workers": max(0, batch_cfg.num_workers),
            "pin_memory": bool(batch_cfg.pin_memory),
            "persistent_workers": bool(batch_cfg.persistent_workers and batch_cfg.num_workers > 0),
            "collate_fn": collator,
            "drop_last": False,
        }
        if batch_cfg.num_workers > 0:
            train_loader_kwargs["prefetch_factor"] = max(1, int(batch_cfg.prefetch_factor))
        return (DataLoader(dataset, **train_loader_kwargs), None)

    samples: List[Dict[str, Tensor]] = []
    for record in records:
        if stage_name == "text_pretrain":
            samples.append(_build_sample_stage1(record, tokenizer=tokenizer, model_cfg=model_cfg, batch_cfg=batch_cfg))
        elif stage_name == "omni_pretrain":
            samples.append(
                _build_sample_stage2(
                    record,
                    tokenizer=tokenizer,
                    model_cfg=model_cfg,
                    batch_cfg=batch_cfg,
                    data_root=data_root,
                    use_raw_media_frontend=use_raw_media_frontend,
                    strict_media_frontend=strict_media_frontend,
                    speech_codec=speech_codec,
                )
            )
        elif stage_name == "talker":
            samples.append(
                _build_sample_stage3(
                    record,
                    tokenizer=tokenizer,
                    model_cfg=model_cfg,
                    batch_cfg=batch_cfg,
                    data_root=data_root,
                    speech_codec=speech_codec,
                )
            )
    if not samples:
        return None, None

    dataset = _ListDataset(samples)
    sampler: Optional[DistributedSampler] = None
    if is_distributed:
        sampler = DistributedSampler(dataset, shuffle=False, drop_last=False)
    eval_loader_kwargs: Dict[str, Any] = {
        "batch_size": batch_cfg.batch_size,
        "shuffle": bool(shuffle and sampler is None),
        "sampler": sampler,
        "num_workers": max(0, batch_cfg.num_workers),
        "pin_memory": bool(batch_cfg.pin_memory),
        "persistent_workers": bool(batch_cfg.persistent_workers and batch_cfg.num_workers > 0),
        "collate_fn": collator,
        "drop_last": False,
    }
    if batch_cfg.num_workers > 0:
        eval_loader_kwargs["prefetch_factor"] = max(1, int(batch_cfg.prefetch_factor))
    return (DataLoader(dataset, **eval_loader_kwargs), sampler)


def iter_infinite_batches(
    loader: DataLoader[Dict[str, Optional[Tensor]]],
    sampler: DistributedSampler | None = None,
    start_epoch: int = 0,
) -> Iterator[Dict[str, Optional[Tensor]]]:
    epoch = max(0, start_epoch)
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
            epoch += 1
        for batch in loader:
            yield batch
