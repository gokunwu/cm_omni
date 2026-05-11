"""Stage-level training configuration parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping

import yaml


def _as_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


@dataclass
class OptimizationConfig:
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    grad_accum_steps: int = 1

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "OptimizationConfig":
        betas_raw = raw.get("betas", (0.9, 0.95))
        if isinstance(betas_raw, (list, tuple)) and len(betas_raw) >= 2:
            betas = (_as_float(betas_raw[0], 0.9), _as_float(betas_raw[1], 0.95))
        else:
            betas = (0.9, 0.95)
        return cls(
            lr=_as_float(raw.get("lr"), 3e-4),
            min_lr=_as_float(raw.get("min_lr"), 3e-5),
            weight_decay=_as_float(raw.get("weight_decay"), 0.0),
            betas=betas,
            grad_clip=_as_float(raw.get("grad_clip"), 1.0),
            grad_accum_steps=max(1, _as_int(raw.get("grad_accum_steps"), 1)),
        )


@dataclass
class ScheduleConfig:
    total_steps: int = 20
    warmup_steps: int = 0
    log_every: int = 5
    save_every: int = 0
    eval_every: int = 0

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "ScheduleConfig":
        return cls(
            total_steps=max(1, _as_int(raw.get("total_steps"), 20)),
            warmup_steps=max(0, _as_int(raw.get("warmup_steps"), 0)),
            log_every=max(1, _as_int(raw.get("log_every"), 5)),
            save_every=max(0, _as_int(raw.get("save_every"), 0)),
            eval_every=max(0, _as_int(raw.get("eval_every"), 0)),
        )


@dataclass
class DataConfig:
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "DataConfig":
        return cls(raw=dict(raw))

    def get_int(self, key: str, default: int) -> int:
        return _as_int(self.raw.get(key), default)

    def get_float(self, key: str, default: float) -> float:
        return _as_float(self.raw.get(key), default)

    def get_str(self, key: str, default: str = "") -> str:
        value = self.raw.get(key, default)
        return str(value) if value is not None else default

    def get_bool(self, key: str, default: bool = False) -> bool:
        return _as_bool(self.raw.get(key), default)


@dataclass
class ParallelConfig:
    launcher: str = "torchrun"
    nnodes: int = 1
    nproc_per_node: int = 1
    fsdp: bool = False
    deepspeed_zero3: bool = False
    deepspeed_config: str = "configs/deepspeed_zero3_bf16.json"
    deepspeed_overlap_comm: bool = True
    deepspeed_reduce_scatter: bool = True
    deepspeed_contiguous_gradients: bool = True

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "ParallelConfig":
        return cls(
            launcher=str(raw.get("launcher", "torchrun")),
            nnodes=max(1, _as_int(raw.get("nnodes"), 1)),
            nproc_per_node=max(1, _as_int(raw.get("nproc_per_node"), 1)),
            fsdp=_as_bool(raw.get("fsdp"), False),
            deepspeed_zero3=_as_bool(raw.get("deepspeed_zero3"), False),
            deepspeed_config=str(raw.get("deepspeed_config", "configs/deepspeed_zero3_bf16.json")),
            deepspeed_overlap_comm=_as_bool(raw.get("deepspeed_overlap_comm"), True),
            deepspeed_reduce_scatter=_as_bool(raw.get("deepspeed_reduce_scatter"), True),
            deepspeed_contiguous_gradients=_as_bool(raw.get("deepspeed_contiguous_gradients"), True),
        )


@dataclass
class LossWeightsConfig:
    text_loss: float = 1.0
    speech_loss: float = 1.0

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "LossWeightsConfig":
        return cls(
            text_loss=_as_float(raw.get("text_loss"), 1.0),
            speech_loss=_as_float(raw.get("speech_loss"), 1.0),
        )


@dataclass
class RuntimeConfig:
    allow_model_download: bool = False
    precision: str = "fp32"
    tokenizer_path: str = ""
    data_root: str = ""
    production_mode: bool = False
    strict_tokenizer: bool = False
    strict_dependencies: bool = False
    enable_raw_media_frontend: bool = False
    strict_media_frontend: bool = False
    strict_speech_codec: bool = False
    speech_codec_backend: str = ""
    speech_codec_path: str = ""
    speech_codec_bandwidth: float = 6.0
    data_manifest_path: str = ""
    strict_data_manifest: bool = False
    enable_data_governance: bool = False
    strict_data_governance: bool = False
    data_governance_profile_path: str = ""
    data_governance_report_dir: str = ""
    fused_adamw: bool = False
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int = 2
    pack_text_sequences: bool = False
    profile_steps: bool = False
    log_grad_stats: bool = False
    save_model_only_every: int = 0

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "RuntimeConfig":
        return cls(
            allow_model_download=_as_bool(raw.get("allow_model_download"), False),
            precision=str(raw.get("precision", "fp32")),
            tokenizer_path=str(raw.get("tokenizer_path", "")),
            data_root=str(raw.get("data_root", "")),
            production_mode=_as_bool(raw.get("production_mode"), False),
            strict_tokenizer=_as_bool(raw.get("strict_tokenizer"), False),
            strict_dependencies=_as_bool(raw.get("strict_dependencies"), False),
            enable_raw_media_frontend=_as_bool(raw.get("enable_raw_media_frontend"), False),
            strict_media_frontend=_as_bool(raw.get("strict_media_frontend"), False),
            strict_speech_codec=_as_bool(raw.get("strict_speech_codec"), False),
            speech_codec_backend=str(raw.get("speech_codec_backend", "")),
            speech_codec_path=str(raw.get("speech_codec_path", "")),
            speech_codec_bandwidth=_as_float(raw.get("speech_codec_bandwidth"), 6.0),
            data_manifest_path=str(raw.get("data_manifest_path", "")),
            strict_data_manifest=_as_bool(raw.get("strict_data_manifest"), False),
            enable_data_governance=_as_bool(raw.get("enable_data_governance"), False),
            strict_data_governance=_as_bool(raw.get("strict_data_governance"), False),
            data_governance_profile_path=str(raw.get("data_governance_profile_path", "")),
            data_governance_report_dir=str(raw.get("data_governance_report_dir", "")),
            fused_adamw=_as_bool(raw.get("fused_adamw"), False),
            pin_memory=_as_bool(raw.get("pin_memory"), False),
            persistent_workers=_as_bool(raw.get("persistent_workers"), False),
            prefetch_factor=max(1, _as_int(raw.get("prefetch_factor"), 2)),
            pack_text_sequences=_as_bool(raw.get("pack_text_sequences"), False),
            profile_steps=_as_bool(raw.get("profile_steps"), False),
            log_grad_stats=_as_bool(raw.get("log_grad_stats"), False),
            save_model_only_every=max(0, _as_int(raw.get("save_model_only_every"), 0)),
        )


@dataclass
class StageConfig:
    stage: str
    model_config: str
    seed: int
    optimization: OptimizationConfig
    schedule: ScheduleConfig
    data: DataConfig
    parallel: ParallelConfig
    loss_weights: LossWeightsConfig
    runtime: RuntimeConfig
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def stage_name(self) -> str:
        return self.stage.strip().lower()

    def model_config_path(self, config_path: str | Path) -> Path:
        model_path_raw = Path(self.model_config)
        if model_path_raw.is_absolute():
            return model_path_raw
        root = Path(config_path).resolve().parent
        cwd_path = (Path.cwd() / model_path_raw).resolve()
        if cwd_path.exists():
            return cwd_path
        return (root / model_path_raw).resolve()


def load_stage_config(path: str | Path, default_stage: str | None = None) -> StageConfig:
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, MutableMapping):
        raise TypeError(f"Stage config root must be a mapping: {config_path}")

    raw = dict(data)
    optimization = OptimizationConfig.from_raw(_as_dict(raw.get("optimization")))
    schedule = ScheduleConfig.from_raw(_as_dict(raw.get("schedule")))
    parallel = ParallelConfig.from_raw(_as_dict(raw.get("parallel")))
    loss_weights = LossWeightsConfig.from_raw(_as_dict(raw.get("loss_weights")))
    runtime = RuntimeConfig.from_raw(_as_dict(raw.get("runtime")))
    stage = str(raw.get("stage", ""))
    model_config = str(raw.get("model_config", ""))
    seed = _as_int(raw.get("seed"), 42)
    if not stage:
        if default_stage is None:
            raise ValueError(f"Missing required 'stage' in config: {config_path}")
        stage = default_stage
    if not model_config:
        model_config = str(config_path)

    return StageConfig(
        stage=stage,
        model_config=model_config,
        seed=seed,
        optimization=optimization,
        schedule=schedule,
        data=DataConfig.from_raw(_as_dict(raw.get("data"))),
        parallel=parallel,
        loss_weights=loss_weights,
        runtime=runtime,
        raw=raw,
    )
