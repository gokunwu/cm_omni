"""FSDP helpers with environment guards for Linux GPU training."""

from __future__ import annotations

import os
import platform
import warnings
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn


@dataclass
class DistributedContext:
    """Basic distributed runtime metadata."""

    is_distributed: bool
    rank: int
    world_size: int
    local_rank: int


try:  # pragma: no cover - optional in CPU-only environments
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import FullStateDictConfig, StateDictType
except Exception:  # pragma: no cover
    FSDP = None  # type: ignore
    FullStateDictConfig = None  # type: ignore
    StateDictType = None  # type: ignore


def is_linux_gpu_env() -> bool:
    """Return True only when running on Linux with CUDA available."""
    return platform.system() == "Linux" and torch.cuda.is_available()


def setup_distributed() -> DistributedContext:
    """Initialize torch.distributed when launched via torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    launched_with_torchrun = "WORLD_SIZE" in os.environ and "RANK" in os.environ
    is_distributed = world_size > 1

    # torchrun can run with WORLD_SIZE=1. FSDP still requires an initialized process group.
    if launched_with_torchrun and not dist.is_initialized():
        backend = "nccl" if is_linux_gpu_env() else "gloo"
        dist.init_process_group(backend=backend)

    if is_linux_gpu_env():
        torch.cuda.set_device(local_rank)

    return DistributedContext(
        is_distributed=is_distributed,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
    )


def cleanup_distributed() -> None:
    """Destroy process group if initialized."""
    if dist.is_initialized():
        dist.destroy_process_group()


def maybe_wrap_fsdp(model: nn.Module, enable_fsdp: bool) -> nn.Module:
    """Wrap model with FSDP only in supported Linux GPU environments."""
    if not enable_fsdp:
        return model

    if not is_linux_gpu_env():
        warnings.warn("FSDP requested but not in Linux+CUDA environment. Using plain model.", stacklevel=2)
        return model

    if FSDP is None:
        warnings.warn("torch.distributed.fsdp unavailable. Using plain model.", stacklevel=2)
        return model

    return FSDP(model)


def is_main_process(ctx: DistributedContext) -> bool:
    """Return True for global rank 0."""
    return ctx.rank == 0


def state_dict_for_checkpoint(model: nn.Module) -> dict:
    """Collect checkpoint state dict safely under FSDP on all ranks."""
    if FSDP is None or not isinstance(model, FSDP) or StateDictType is None or FullStateDictConfig is None:
        return model.state_dict()
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        return model.state_dict()
