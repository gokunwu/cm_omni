"""Simple performance tuning heuristics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class PerfSample:
    step: int
    tokens_per_sec: float
    gpu_util: float
    gpu_mem_gb: float


def compute_effective_tokens_per_step(*, micro_batch_size: int, seq_len: int, grad_accum_steps: int, world_size: int) -> int:
    return max(1, int(micro_batch_size)) * max(1, int(seq_len)) * max(1, int(grad_accum_steps)) * max(1, int(world_size))


def recommend_grad_accum_steps(*, target_global_batch: int, micro_batch_size: int, world_size: int) -> int:
    denom = max(1, int(micro_batch_size) * int(world_size))
    return max(1, (int(target_global_batch) + denom - 1) // denom)


def recommend_micro_batch_size(
    samples: Sequence[PerfSample],
    *,
    current_micro_batch: int,
    target_gpu_util: float = 0.92,
    max_gpu_mem_gb: float = 78.0,
) -> int:
    if not samples:
        return max(1, int(current_micro_batch))
    util = sum(max(0.0, min(1.0, s.gpu_util)) for s in samples) / float(len(samples))
    mem = sum(max(0.0, s.gpu_mem_gb) for s in samples) / float(len(samples))
    current = max(1, int(current_micro_batch))
    if util < target_gpu_util * 0.85 and mem < max_gpu_mem_gb * 0.85:
        return current + 1
    if mem > max_gpu_mem_gb * 0.98:
        return max(1, current - 1)
    return current

