"""Loss monitoring utilities with per-modality stats."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from statistics import mean
from typing import Deque, Dict, Iterable


@dataclass
class SmoothedMetric:
    """Rolling-window metric tracker."""

    window_size: int = 50

    def __post_init__(self) -> None:
        self.values: Deque[float] = deque(maxlen=self.window_size)

    def update(self, value: float) -> None:
        self.values.append(float(value))

    @property
    def avg(self) -> float:
        if not self.values:
            return 0.0
        return mean(self.values)

    @property
    def latest(self) -> float:
        if not self.values:
            return 0.0
        return float(self.values[-1])


class LossMonitor:
    """Track total and modality-specific losses for logging."""

    def __init__(self, window_size: int = 50) -> None:
        self.window_size = window_size
        self.metrics: Dict[str, SmoothedMetric] = defaultdict(lambda: SmoothedMetric(window_size=window_size))

    def update(self, **losses: float) -> None:
        for name, value in losses.items():
            self.metrics[name].update(float(value))

    def summary(self) -> Dict[str, float]:
        return {f"{name}_avg": metric.avg for name, metric in self.metrics.items()}

    def latest(self) -> Dict[str, float]:
        return {name: metric.latest for name, metric in self.metrics.items()}

    def format_line(self, keys: Iterable[str] | None = None) -> str:
        parts = []
        selected = keys if keys is not None else self.metrics.keys()
        for key in selected:
            metric = self.metrics.get(key)
            if metric is None:
                continue
            parts.append(f"{key}: {metric.latest:.4f} (avg {metric.avg:.4f})")
        return " | ".join(parts)
